"""BM25 trên toàn bộ 57.600 đoạn trả lời, để hỏi được câu bất kỳ (demo dùng file này).

Train và evaluate vẫn dùng 50 ứng viên tính sẵn của FinBERT-QA, không dùng file này.

    python src/retrieve.py      # đo Recall@50 trên valid, khoảng 1 phút
"""
import re

import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from data import load_split, load_texts


def _stem(w):
    """Bỏ đuôi số nhiều: loans -> loan, companies -> company."""
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


def tokenize(text):
    return [_stem(w) for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in ENGLISH_STOP_WORDS]


class BM25Retriever:
    def __init__(self, docid2text, k1=0.9, b=0.4):
        self.ids = list(docid2text)
        self.bm25 = BM25Okapi([tokenize(docid2text[i]) for i in self.ids], k1=k1, b=b)

    def search(self, question, k=50):
        """list[(docid, điểm)] tốt nhất trước. Đoạn không chứa từ nào của câu hỏi thì bị bỏ."""
        s = self.bm25.get_scores(tokenize(question))
        top = np.argsort(-s, kind="stable")[:k]
        return [(self.ids[i], float(s[i])) for i in top if s[i] > 0]


if __name__ == "__main__":
    qid2text, docid2text = load_texts()
    retriever = BM25Retriever(docid2text)
    valid = load_split("valid")
    hit = sum(bool({d for d, _ in retriever.search(qid2text[q], 50)} & set(pos)) for q, pos, _ in valid)
    print(f"Recall@50 trên valid: {hit / len(valid):.3f} ({len(valid)} câu)")
