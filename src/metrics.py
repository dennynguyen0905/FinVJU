"""Metric xếp hạng theo FinBERT-QA / FiQA: nDCG@10, MRR@10, Precision@1.

Quan hệ nhị phân (đúng/sai). Câu hỏi không có đáp án đúng trong 50 ứng viên
vẫn được tính (điểm 0) -> điểm bị chặn trên bởi Recall@50 của retriever BM25.
"""
import math


def ndcg_at_k(ranked_ids, pos_ids, k=10):
    pos = set(pos_ids)
    dcg = sum(1.0 / math.log2(i + 2) for i, d in enumerate(ranked_ids[:k]) if d in pos)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(pos), k)))
    return dcg / ideal if ideal > 0 else 0.0


def mrr_at_k(ranked_ids, pos_ids, k=10):
    pos = set(pos_ids)
    for i, d in enumerate(ranked_ids[:k]):
        if d in pos:
            return 1.0 / (i + 1)
    return 0.0


def precision_at_k(ranked_ids, pos_ids, k=1):
    pos = set(pos_ids)
    return sum(1 for d in ranked_ids[:k] if d in pos) / k


def evaluate_rankings(rankings, samples):
    """rankings: dict qid -> list answer_id đã xếp hạng (tốt nhất trước)."""
    n = len(samples)
    nd = mr = p1 = 0.0
    for qid, pos_ids, _ in samples:
        r = rankings[qid]
        nd += ndcg_at_k(r, pos_ids, 10)
        mr += mrr_at_k(r, pos_ids, 10)
        p1 += precision_at_k(r, pos_ids, 1)
    return {"nDCG@10": nd / n, "MRR@10": mr / n, "P@1": p1 / n}
