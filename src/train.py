"""Fine-tune cross-encoder (BERT-family) cho xếp hạng câu trả lời FiQA.

Mỗi lần chạy tạo một thư mục mới runs/<thời gian>_<tên>/ (xem src/tracking.py).

Ví dụ:
    python src/train.py --model ProsusAI/finbert --name finbert
    python src/train.py --model bert-base-uncased --name bert-base
    python src/train.py --model cross-encoder/ms-marco-MiniLM-L-12-v2 --name msmarco-minilm
"""
import argparse
import json
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup
from tqdm import tqdm

from data import load_split, load_texts, build_train_pairs
from metrics import evaluate_rankings
from rerank import rerank_samples
from tracking import Run


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def train_model(args, run):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    qid2text, docid2text = load_texts()
    train, valid = load_split("train"), load_split("valid")
    if args.limit:
        train, valid = train[: args.limit], valid[: max(10, args.limit // 5)]
    print(f"train {len(train)} q | valid {len(valid)} q | device {device}")

    tok = AutoTokenizer.from_pretrained(args.model)
    # num_labels=1: một logit "mức độ liên quan" + BCE. Với cross-encoder MS MARCO thì giữ nguyên head đã train.
    # ignore_mismatched_sizes: ProsusAI/finbert có head 3 lớp (sentiment), cần khởi tạo lại head 1 logit.
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=1, ignore_mismatched_sizes=True).to(device)

    def collate(batch):
        qs, ps, ys = zip(*batch)
        enc = tok(list(qs), list(ps), truncation="only_second", max_length=args.max_len,
                  padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(ys, dtype=torch.float)
        return enc

    steps_per_epoch = len(build_train_pairs(train, qid2text, docid2text, args.neg_per_pos, seed=0)) // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total_steps), total_steps)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss()

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        # mỗi epoch lấy bộ negative khác nhau
        pairs = build_train_pairs(train, qid2text, docid2text, args.neg_per_pos, seed=args.seed + epoch)
        if epoch == 1:
            run.log_input(args.model, train, valid, pairs)
        loader = DataLoader(pairs, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
        model.train()
        t0, running = time.time(), 0.0
        bar = tqdm(loader, desc=f"epoch {epoch}/{args.epochs}")
        for i, batch in enumerate(bar, 1):
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
                logits = model(**batch).logits.squeeze(-1)
            loss = loss_fn(logits.float(), labels)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            running += loss.item()
            if i % 50 == 0:
                bar.set_postfix(loss=f"{running / i:.4f}")
        train_loss = running / len(loader)

        rankings = rerank_samples(model, tok, valid, qid2text, docid2text, device, args.max_len,
                                  desc=f"valid e{epoch}")
        m = evaluate_rankings(rankings, valid)
        rec = {"epoch": epoch, "train_loss": train_loss, "time_s": time.time() - t0, **{f"valid_{k}": v for k, v in m.items()}}
        print(json.dumps(rec, ensure_ascii=False))
        if m["nDCG@10"] > best:
            best = m["nDCG@10"]
            model.save_pretrained(run.checkpoint)
            tok.save_pretrained(run.checkpoint)
            run.log_best(epoch, best)
            print(f"  -> lưu checkpoint (valid nDCG@10 = {best:.4f})")
        run.log_epoch(rec)

    print("xong. best valid nDCG@10 =", round(best, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="tên model HuggingFace hoặc thư mục local")
    ap.add_argument("--name", required=True, help="tên ngắn của lần train, vd: finbert, finbert-lr3e6")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--neg_per_pos", type=int, default=4)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="chỉ dùng N câu hỏi đầu (chạy thử nhanh)")
    args = ap.parse_args()

    run = Run(args.name, vars(args))
    print("ghi vào", run.dir)
    try:
        train_model(args, run)
    except KeyboardInterrupt:
        run.finish("dừng giữa chừng")
        raise
    except Exception as e:
        run.finish("lỗi", f"{type(e).__name__}: {e}")
        raise
    run.finish("xong")


if __name__ == "__main__":
    main()
