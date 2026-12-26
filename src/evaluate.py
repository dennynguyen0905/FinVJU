"""Đánh giá trên tập valid/test. Nếu model là checkpoint của một run thì điểm cũng được ghi vào eval.json của run đó.

    python src/evaluate.py --baseline                       # thứ tự gốc của retriever BM25 (chưa rerank)
    python src/evaluate.py --model runs/<run_id>/checkpoint # model đã fine-tune
    python src/evaluate.py --model cross-encoder/ms-marco-MiniLM-L-12-v2 --name zero-shot-msmarco
    python src/evaluate.py --data finqa --baseline --split valid             # FinQA; --scope report: tìm trên mọi trang
"""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from data import ROOT, load_split, load_texts
from finqa import LANGS, as_ranking, bm25_rankings
from metrics import evaluate_rankings
from rerank import rerank_samples
from tracking import record_eval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--baseline", action="store_true", help="giữ nguyên thứ tự ứng viên từ BM25")
    ap.add_argument("--data", default="fiqa", choices=["fiqa", "finqa"])
    ap.add_argument("--lang", default="en", choices=LANGS, help="FinQA: bản ngôn ngữ, xem src/finqa.py")
    ap.add_argument("--scope", default="page", choices=["page", "report"],
                    help="FinQA: tìm trong một trang, hoặc trong mọi trang của cùng báo cáo")
    ap.add_argument("--split", default="test", choices=["train", "valid", "test"], help="train: chỉ để lấy dòng cho model sinh phép tính")
    ap.add_argument("--name", help="tên hiển thị trong results/")
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0, help="chỉ chấm N câu đầu (kiểm tra nhanh)")
    args = ap.parse_args()
    assert args.baseline or args.model, "cần --model hoặc --baseline"

    if args.data == "finqa":
        samples, qid2text, docid2text = as_ranking(args.split, args.scope, args.lang)
    else:
        samples, (qid2text, docid2text) = load_split(args.split), load_texts()
    key = args.split + ("_report" if args.scope == "report" else "") + ("" if args.lang == "en" else f"_{args.lang}")
    if args.limit:
        samples, key = samples[: args.limit], f"{key}_limit{args.limit}"
    if args.baseline:
        name = args.name or {"fiqa": "bm25-baseline", "finqa": "finqa-bm25"}[args.data]
        rankings = (bm25_rankings(samples, qid2text, docid2text) if args.data == "finqa"
                    else {qid: list(cands) for qid, _, cands in samples})
    else:
        name = args.name or Path(args.model).parent.name or args.model
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForSequenceClassification.from_pretrained(args.model).to(device)
        rankings = rerank_samples(model, tok, samples, qid2text, docid2text, device, args.max_len,
                                  args.batch_size, desc=f"{args.split}")

    res = {"name": name, "data": args.data, "split": key, "n_questions": len(samples)}
    if args.data == "fiqa":
        res["recall@50_upper_bound"] = sum(1 for _, pos, c in samples if set(pos) & set(c)) / len(samples)
    else:
        res["avg_candidates"] = sum(len(c) for _, _, c in samples) / len(samples)
    res.update(evaluate_rankings(rankings, samples, args.data))
    print(json.dumps(res, indent=2))
    d = ROOT / "results"
    d.mkdir(exist_ok=True)
    (d / f"{name}_{key}.json").write_text(json.dumps(res, indent=2))
    # Thứ hạng từng câu, để phân tích lỗi và kiểm định mà không phải chấm lại
    (d / "rankings").mkdir(exist_ok=True)
    (d / "rankings" / f"{name}_{key}.json").write_text(json.dumps(rankings))
    if args.model and record_eval(args.model, key, {**res, "max_len": args.max_len}):
        print("đã ghi vào eval.json của run")


if __name__ == "__main__":
    main()
