"""Đánh giá trên tập valid/test. Nếu model là checkpoint của một run thì điểm cũng được ghi vào eval.json của run đó.

    python src/evaluate.py --baseline                       # thứ tự gốc của retriever BM25 (chưa rerank)
    python src/evaluate.py --model runs/<run_id>/checkpoint # model đã fine-tune
    python src/evaluate.py --model cross-encoder/ms-marco-MiniLM-L-12-v2 --name zero-shot-msmarco
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data import ROOT, load_split, load_texts
from metrics import evaluate_rankings
from rerank import rerank_samples
from tracking import record_eval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--baseline", action="store_true", help="giữ nguyên thứ tự ứng viên từ BM25")
    ap.add_argument("--split", default="test", choices=["valid", "test"])
    ap.add_argument("--name", help="tên hiển thị trong results/")
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="chỉ chấm N câu đầu (kiểm tra nhanh)")
    args = ap.parse_args()
    assert args.baseline or args.model, "cần --model hoặc --baseline"

    samples = load_split(args.split)
    key = args.split
    if args.limit:
        samples, key = samples[: args.limit], f"{args.split}_limit{args.limit}"
    if args.baseline:
        name = args.name or "bm25-baseline"
        rankings = {qid: list(cands) for qid, _, cands in samples}
    else:
        name = args.name or Path(args.model).parent.name or args.model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        qid2text, docid2text = load_texts()
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForSequenceClassification.from_pretrained(args.model).to(device)
        rankings = rerank_samples(model, tok, samples, qid2text, docid2text, device, args.max_len,
                                  args.batch_size, desc=f"{args.split}")

    m = evaluate_rankings(rankings, samples)
    recall50 = sum(1 for _, pos, c in samples if set(pos) & set(c)) / len(samples)
    res = {"name": name, "split": args.split, "n_questions": len(samples), "recall@50_upper_bound": recall50, **m}
    print(json.dumps(res, indent=2))
    d = ROOT / "results"
    d.mkdir(exist_ok=True)
    (d / f"{name}_{key}.json").write_text(json.dumps(res, indent=2))
    if args.model and record_eval(args.model, key, {**res, "max_len": args.max_len}):
        print("đã ghi vào eval.json của run")


if __name__ == "__main__":
    main()
