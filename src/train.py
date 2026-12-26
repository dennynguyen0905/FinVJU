"""Fine-tune cross-encoder (BERT-family): xếp hạng câu trả lời (FiQA) hoặc tìm dòng chứng cứ trong báo cáo (FinQA).

Mỗi lần chạy tạo một thư mục mới runs/<thời gian>_<tên>/ (xem src/tracking.py).

Ví dụ:
    python src/train.py --model ProsusAI/finbert --name finbert
    python src/train.py --model bert-base-uncased --name bert-base
    python src/train.py --model cross-encoder/ms-marco-MiniLM-L-12-v2 --name msmarco-minilm
    python src/train.py --data finqa --model ProsusAI/finbert --name finqa-finbert
    python src/train.py --data finqa-m --model BAAI/bge-reranker-v2-m3 --freeze_emb --name multi-bge        # Anh + Việt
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
from finqa import LANGS, as_ranking
from metrics import TASK_METRICS, evaluate_rankings
from rerank import rerank_samples
from tracking import Run


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def pick_languages(by_lang, seed, n_native):
    """Câu hỏi của một epoch: mọi câu tiếng Anh, mỗi câu thêm một bản có tiếng Việt chọn ngẫu nhiên, và n_native câu trên báo cáo Việt Nam."""
    rng = random.Random(seed)
    out = list(by_lang.get("en", []))
    others = [l for l in ("vi", "mix", "xmix") if l in by_lang]
    if others:
        weight = {"vi": 45, "mix": 45, "xmix": 10}
        for same in zip(*(by_lang[l] for l in others), strict=True):
            out.append(rng.choices(same, [weight[l] for l in others])[0])
    native = by_lang.get("native", [])
    return out + rng.sample(native, min(n_native, len(native)))


def train_model(args, run):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.data == "finqa":
        (train, q1, d1), (valid, q2, d2) = as_ranking("train"), as_ranking("valid")
        qid2text, docid2text = {**q1, **q2}, {**d1, **d2}
    elif args.data == "finqa-m":
        qid2text, docid2text, by_lang, valid_by = {}, {}, {}, {}
        for lang in args.langs.split(","):
            for split, to in (("train", by_lang), ("valid", valid_by)):
                to[lang], q, d = as_ranking(split, lang=lang)
                to[lang] = to[lang][: (args.limit if split == "train" else max(10, args.limit // 5)) if args.limit else None]
                qid2text.update(q)
                docid2text.update(d)
        train = pick_languages(by_lang, args.seed, args.native)
        valid = [s for v in valid_by.values() for s in v]
    else:
        qid2text, docid2text = load_texts()
        train, valid = load_split("train"), load_split("valid")
    select = TASK_METRICS[args.data][0]
    if args.limit and args.data != "finqa-m":
        train, valid = train[: args.limit], valid[: max(10, args.limit // 5)]
    print(f"train {len(train)} q | valid {len(valid)} q | device {device}")

    tok = AutoTokenizer.from_pretrained(args.model)
    # num_labels=1: một logit "mức độ liên quan" + BCE. Với cross-encoder MS MARCO thì giữ nguyên head đã train.
    # ignore_mismatched_sizes: ProsusAI/finbert có head 3 lớp (sentiment), cần khởi tạo lại head 1 logit.
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=1, ignore_mismatched_sizes=True, dtype=torch.float32).to(device)
    if args.freeze_emb:                                              # bảng từ của XLM-R rất lớn, không train để đỡ 2 GB VRAM
        model.get_input_embeddings().weight.requires_grad_(False)

    def collate(batch):
        qs, ps, ys = zip(*batch)
        enc = tok(list(qs), list(ps), truncation="only_second", max_length=args.max_len,
                  padding=True, return_tensors="pt")
        enc["labels"] = torch.tensor(ys, dtype=torch.float)
        return enc

    steps_per_epoch = len(build_train_pairs(train, qid2text, docid2text, args.neg_per_pos, seed=0)) // args.batch_size
    total_steps = steps_per_epoch * args.epochs
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total_steps), total_steps)
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loss_fn = torch.nn.BCEWithLogitsLoss()

    best = -1.0
    for epoch in range(1, args.epochs + 1):
        if args.data == "finqa-m":
            train = pick_languages(by_lang, args.seed + epoch, args.native)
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
        each = {}
        if args.data == "finqa-m":
            each = {l: evaluate_rankings(rankings, v, args.data) for l, v in valid_by.items()}
            m = {k: sum(e[k] for e in each.values()) / len(each) for k in TASK_METRICS[args.data]}
        else:
            m = evaluate_rankings(rankings, valid, args.data)
        rec = {"epoch": epoch, "train_loss": train_loss, "time_s": time.time() - t0, **{f"valid_{k}": v for k, v in m.items()},
               **{f"valid_{k}_{l}": v for l, e in each.items() for k, v in e.items()}}
        print(json.dumps(rec, ensure_ascii=False))
        if m[select] > best:
            best = m[select]
            half = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()} if args.half else None
            model.save_pretrained(run.checkpoint, state_dict=half)
            tok.save_pretrained(run.checkpoint)
            run.log_best(epoch, best, select)
            print(f"  -> lưu checkpoint (valid {select} = {best:.4f})")
        run.log_epoch(rec)

    print(f"xong. best valid {select} =", round(best, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="tên model HuggingFace hoặc thư mục local")
    ap.add_argument("--name", required=True, help="tên ngắn của lần train, vd: finbert, finbert-lr3e6")
    ap.add_argument("--data", default="fiqa", choices=["fiqa", "finqa", "finqa-m"])
    ap.add_argument("--langs", default=",".join(LANGS), help="finqa-m: các bản ngôn ngữ, xem src/finqa.py")
    ap.add_argument("--native", type=int, default=5000, help="finqa-m: số câu trên báo cáo Việt Nam mỗi epoch")
    ap.add_argument("--freeze_emb", action="store_true", help="không train bảng từ, đỡ VRAM với model đa ngôn ngữ")
    ap.add_argument("--half", action="store_true", help="lưu checkpoint 16 bit, nhẹ một nửa")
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
