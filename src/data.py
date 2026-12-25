"""Nạp dữ liệu FiQA (Task 2) đã chia sẵn bởi FinBERT-QA.

Mỗi mẫu trong *_set_50.pickle có dạng:
    [question_id, [answer_id đúng], [50 answer_id ứng viên từ BM25]]
"""
import pickle
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


class _SafeUnpickler(pickle.Unpickler):
    """Chỉ cho phép kiểu dữ liệu cơ bản (list/dict/int/str) - chặn mọi class/hàm lạ,
    vì file pickle tải từ internet có thể chứa code độc hại."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"blocked global {module}.{name}")


def load_pickle(path):
    with open(path, "rb") as f:
        return _SafeUnpickler(f).load()


def load_texts():
    qid2text = load_pickle(DATA / "id_to_text" / "qid_to_text.pickle")
    docid2text = load_pickle(DATA / "id_to_text" / "docid_to_text.pickle")
    return qid2text, docid2text


def load_split(split):
    """split in {'train','valid','test'} -> list[[qid, [pos ids], [cand ids]]]"""
    return load_pickle(DATA / "pickle" / f"{split}_set_50.pickle")


def build_train_pairs(samples, qid2text, docid2text, neg_per_pos=4, seed=0):
    """Pointwise: (câu hỏi, đoạn trả lời, nhãn 0/1).

    Với mỗi (câu hỏi, đáp án đúng) lấy `neg_per_pos` đáp án sai ngẫu nhiên từ
    50 ứng viên BM25 (hard negatives). Gọi lại với seed khác mỗi epoch để đổi negatives.
    """
    rng = random.Random(seed)
    pairs = []
    for qid, pos_ids, cand_ids in samples:
        q = qid2text[qid]
        pos_set = set(pos_ids)
        negs = [c for c in cand_ids if c not in pos_set]
        for p in pos_ids:
            pairs.append((q, docid2text[p], 1))
            for n in rng.sample(negs, min(neg_per_pos, len(negs))):
                pairs.append((q, docid2text[n], 0))
    rng.shuffle(pairs)
    return pairs
