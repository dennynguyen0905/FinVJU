"""Train model sinh phép tính trên FinQA (giai đoạn 2). Mỗi lần chạy ghi vào một thư mục mới trong runs/.

    python src/train_gen.py --model ProsusAI/finbert --retriever <run_id tìm dòng> --name gen-finbert

Cần thứ hạng dòng do model tìm dòng chấm sẵn cho train và valid:
    python src/evaluate.py --data finqa --model runs/<run_id>/checkpoint --split train   (và --split valid)

Nhiều ngôn ngữ: --langs en,vi,mix,xmix,native (cần evaluate.py --lang ... chấm sẵn cho từng bản). Điểm chọn checkpoint là trung bình các bản.

Sau mỗi epoch có lưu runs/<run_id>/resume.pt (nặng gấp 3 model, tự xoá khi train xong). Bị dừng giữa chừng thì chạy tiếp,
siêu tham số lấy từ run cũ, kết quả ghi vào một run mới:
    python src/train_gen.py --resume <run_id bị dừng> --name gen-finbert
"""
import argparse
import json
import math
import os
import shutil
import time

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import get_linear_schedule_with_warmup

from data import ROOT
from generator import Collator, ProgramGenerator, finqa_examples, load_tokenizer, lookup_examples, to_device
from program import execute, same_answer, same_program, to_text
from tracking import RUNS, Run, read_json
from train import pick_languages, set_seed


def predict(model, collate, examples, device, beam=1, batch_size=32):
    """Mỗi câu: chương trình điểm cao nhất mà tính ra được kết quả (nếu không có thì chương trình đầu)."""
    model.eval()
    out = []
    order = sorted(range(len(examples)), key=lambda i: len(examples[i]["c"]))
    for i in tqdm(range(0, len(order), batch_size), desc="sinh phép tính"):
        batch = [examples[j] for j in order[i : i + batch_size]]
        b = to_device(collate([{**x, "gold": None} for x in batch]), device)
        for j, x, cands in zip(order[i : i + batch_size], batch, model.generate(b["enc"], b["span"], b["kind"], b["opts"], beam)):
            runs = [(p, execute(p, x["table"])[0]) for _, p in cands]
            out.append((j, next((r for r in runs if r[1] is not None), runs[0] if runs else ([], None))))
    return [r for _, r in sorted(out, key=lambda x: x[0])]


def score(preds, examples):
    n = len(examples)
    return {"ExeAcc": sum(same_answer(a, x["answer"]) for (_, a), x in zip(preds, examples)) / n,
            "ProgAcc": sum(bool(p) and same_program(p, x["gold"]) for (p, _), x in zip(preds, examples)) / n}


def ranking_file(retriever, split, lang="en"):
    path = ROOT / "results" / "rankings" / f"{retriever}_{split}{'' if lang == 'en' else '_' + lang}.json"
    if not path.exists():
        raise SystemExit(f"thiếu {path.name}: chạy evaluate.py --data finqa --split {split} --lang {lang} cho model tìm dòng trước")
    return path


def save_state(run, epoch, best, model, opt, sched):
    """Ghi ra file tạm rồi mới đổi tên, để bị dừng đúng lúc đang ghi thì bản cũ vẫn còn."""
    tmp = run.dir / "resume.tmp"
    torch.save({"epoch": epoch, "best": best, "output": run.output, "history": run.eval["valid_per_epoch"], "model": model.state_dict(),
                "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all()}, tmp)
    os.replace(tmp, run.dir / "resume.pt")


def load_state(run, old, model, opt, sched):
    """Nạp trạng thái của run bị dừng, chép điểm từng epoch và checkpoint tốt nhất sang run mới. Trả về (epoch đã xong, điểm tốt nhất)."""
    s = torch.load(RUNS / old / "resume.pt", map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(s["model"])
    opt.load_state_dict(s["opt"])
    sched.load_state_dict(s["sched"])
    if (RUNS / old / "checkpoint").exists():
        shutil.copytree(RUNS / old / "checkpoint", run.checkpoint)
    run.log_best(s["output"]["best_epoch"], s["best"], "ExeAcc")
    for rec in s["history"]:
        run.log_epoch(rec)
    torch.set_rng_state(s["rng"])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda_rng"])
    return s["epoch"], s["best"]


def train_model(args, run):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = load_tokenizer(args.model)
    collate = Collator(tok, args.max_len)
    langs = args.langs.split(",") if args.langs else ["en"]
    files = {(s, l): ranking_file(args.retriever, s, l) for s in ("train", "valid") for l in langs}
    valid_by = {l: finqa_examples("valid", files["valid", l], args.top_facts, limit=args.limit and max(20, args.limit // 5), lang=l) for l in langs}
    valid = [x for v in valid_by.values() for x in v]
    lookup_langs = [l for l in langs if l in ("en", "vi")]
    valid_lookup = [x for l in lookup_langs for x in lookup_examples("valid", args.top_facts, seed=0, limit=args.limit and 20, lang=l)]

    def train_set(epoch):
        seed = args.seed + epoch
        by = {l: finqa_examples("train", files["train", l], args.top_facts, train=True, seed=seed, limit=args.limit, lang=l) for l in langs}
        ex = pick_languages(by, seed, args.native) if args.langs else by["en"]
        n = round(args.lookup * len(ex) / len(lookup_langs)) if lookup_langs else 0
        return ex + [x for l in lookup_langs if n for x in lookup_examples("train", args.top_facts, seed=seed, limit=n, lang=l)]

    first = train_set(1)
    usable = sum(collate._gold(x["gold"], [("num", w) for w in x["q"] + x["c"]] + [("row", r) for r, _, _ in x["rows"]]) is not None for x in first)
    print(f"train {len(first)} câu (viết được {usable}) | valid {len(valid)} | tra số {len(valid_lookup)} | device {device}")
    run.log_custom_input(args.model, [f.relative_to(ROOT).as_posix() for f in files.values()], {
        "retriever": args.retriever, "n_train_examples": len(first), "n_train_usable": usable, "n_valid_questions": len(valid),
        "n_valid_lookup": len(valid_lookup), "format": "[CLS] câu hỏi [SEP] các dòng chứng cứ [SEP] -> chương trình",
        "example": {"question": " ".join(first[0]["q"]), "facts": " ".join(first[0]["c"])[:500], "program": to_text(first[0]["gold"])}})

    model = ProgramGenerator(args.model, args.dropout).to(device)
    if args.freeze_emb:                                              # bảng từ của XLM-R rất lớn, không train để đỡ 2 GB VRAM
        model.encoder.get_input_embeddings().weight.requires_grad_(False)
    seen = {id(p) for p in model.encoder.parameters()}
    enc = [p for p in model.encoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([{"params": enc, "lr": args.lr}, {"params": [p for p in model.parameters() if id(p) not in seen], "lr": args.lr_decoder}],
                            weight_decay=0.01)
    total = args.epochs * (len(first) // args.batch_size + 1)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total), total)

    done, best = load_state(run, args.resume, model, opt, sched) if args.resume else (0, -1.0)
    if done:
        print(f"train tiếp từ sau epoch {done} của {args.resume}, valid ExeAcc tốt nhất {best:.4f}", flush=True)
    for epoch in range(done + 1, args.epochs + 1):
        def batches(items):
            b = collate(items)
            if "target" in b:
                return b
            ok = [x for x in items if "target" in collate([x])]   # bỏ câu không viết được từ đầu vào
            return collate(ok) if ok else None
        loader = DataLoader(train_set(epoch), batch_size=args.batch_size // args.accum, shuffle=True, collate_fn=batches)
        model.train()
        t0, running, steps = time.time(), 0.0, 0
        bar = tqdm(loader, desc=f"epoch {epoch}/{args.epochs}")
        for batch in bar:
            if batch is None:
                continue
            b = to_device(batch, device)
            loss = model.loss(b["enc"], b["span"], b["kind"], b["target"])
            (loss / args.accum).backward()
            running, steps = running + loss.item(), steps + 1
            if not math.isfinite(running):
                raise RuntimeError(f"loss hỏng (NaN hoặc vô cực) ở epoch {epoch}, bước {steps}")
            if steps % args.accum and steps < len(loader):
                continue
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            if steps % 50 < args.accum:
                bar.set_postfix(loss=f"{running / steps:.4f}")
        preds, each, i = predict(model, collate, valid, device), {}, 0
        for l, v in valid_by.items():
            each[l], i = score(preds[i: i + len(v)], v), i + len(v)
        m = {k: sum(e[k] for e in each.values()) / len(each) for k in ("ExeAcc", "ProgAcc")}
        look = score(predict(model, collate, valid_lookup, device), valid_lookup)["ExeAcc"]
        rec = {"epoch": epoch, "train_loss": running / max(1, steps), "time_s": time.time() - t0,
               **{f"valid_{k}": v for k, v in m.items()}, "valid_LookupAcc": look,
               **({f"valid_{k}_{l}": v for l, e in each.items() for k, v in e.items()} if args.langs else {})}
        print(json.dumps(rec, ensure_ascii=False), flush=True)
        if m["ExeAcc"] > best:
            best = m["ExeAcc"]
            model.save(run.checkpoint, tok, {"base_model": args.model, "retriever": args.retriever, "top_facts": args.top_facts, "max_len": args.max_len})
            run.log_best(epoch, best, "ExeAcc")
            print(f"  -> lưu checkpoint (valid ExeAcc = {best:.4f})", flush=True)
        run.log_epoch(rec)
        save_state(run, epoch, best, model, opt, sched)
    for folder in {run.dir, RUNS / (args.resume or run.id)}:
        (folder / "resume.pt").unlink(missing_ok=True)
        (folder / "resume.tmp").unlink(missing_ok=True)
    print("xong. best valid ExeAcc =", round(best, 4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resume", metavar="RUN_ID", help="train tiếp run bị dừng; chỉ cần thêm --name")
    ap.add_argument("--model")
    ap.add_argument("--retriever", help="run_id của model tìm dòng, hoặc tên trong results/rankings/")
    ap.add_argument("--name", required=True)
    ap.add_argument("--langs", default="", help="nhiều ngôn ngữ, ví dụ en,vi,mix,xmix,native; bỏ trống = chỉ tiếng Anh")
    ap.add_argument("--native", type=int, default=5000, help="số câu trên báo cáo Việt Nam mỗi epoch")
    ap.add_argument("--freeze_emb", action="store_true", help="không train bảng từ, đỡ VRAM với model đa ngôn ngữ")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=2e-5, help="learning rate của encoder")
    ap.add_argument("--lr_decoder", type=float, default=2e-4)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--accum", type=int, default=1, help="chia mỗi batch thành mấy phần để đỡ tốn VRAM, cộng dồn gradient")
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--top_facts", type=int, default=3)
    ap.add_argument("--lookup", type=float, default=0.15, help="tỉ lệ câu tra một con số thêm vào mỗi epoch, 0 = không thêm")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--warmup", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.resume:
        if not (RUNS / args.resume / "resume.pt").exists():
            ap.error(f"{args.resume} không có resume.pt nên không train tiếp được")
        old = read_json(RUNS / args.resume / "config.json")["hyperparameters"]
        vars(args).update({k: v for k, v in old.items() if k not in ("data", "name", "resume")})
    elif not (args.model and args.retriever):
        ap.error("cần --model và --retriever (hoặc --resume)")

    run = Run(args.name, {"data": "finqa-gen-m" if args.langs else "finqa-gen", **vars(args)})
    print("ghi vào", run.dir)
    run.guard(lambda: train_model(args, run))


if __name__ == "__main__":
    main()
