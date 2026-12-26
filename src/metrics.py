"""Metric xếp hạng. FiQA: nDCG@10, MRR@10, Precision@1 (theo FinBERT-QA). FinQA: Recall@3, Recall@5 (theo bài báo), MRR@10.

Quan hệ nhị phân (đúng/sai). Câu hỏi không có đáp án đúng trong 50 ứng viên
vẫn được tính (điểm 0) -> điểm bị chặn trên bởi Recall@50 của retriever BM25.
"""
import math

# Metric của từng bộ dữ liệu; metric đầu tiên dùng để chọn checkpoint
TASK_METRICS = {"fiqa": ("nDCG@10", "MRR@10", "P@1"), "finqa": ("Recall@3", "Recall@5", "MRR@10")}
TASK_METRICS["finqa-m"] = TASK_METRICS["finqa"]      # nhiều ngôn ngữ: trung bình của từng bản ngôn ngữ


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


def recall_at_k(ranked_ids, pos_ids, k):
    """Tỉ lệ dòng đúng nằm trong top-k, cách tính của FinQA."""
    return len(set(ranked_ids[:k]) & set(pos_ids)) / len(set(pos_ids))


FUNCS = {"nDCG@10": lambda r, p: ndcg_at_k(r, p, 10), "MRR@10": lambda r, p: mrr_at_k(r, p, 10),
         "P@1": lambda r, p: precision_at_k(r, p, 1),
         "Recall@3": lambda r, p: recall_at_k(r, p, 3), "Recall@5": lambda r, p: recall_at_k(r, p, 5)}


def evaluate_rankings(rankings, samples, task="fiqa"):
    """rankings: dict qid -> list answer_id đã xếp hạng (tốt nhất trước)."""
    return {m: sum(FUNCS[m](rankings[q], pos) for q, pos, _ in samples) / len(samples) for m in TASK_METRICS[task]}
