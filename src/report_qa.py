"""Hỏi đáp trên một báo cáo đã tách dòng (src/pdf_report.py): BM25 lọc nhanh -> model tìm dòng -> model sinh phép tính.

    python src/report_qa.py --retriever runs/<run_id>/checkpoint [--generator runs/<run_id>/checkpoint]
        # chấm trên bộ câu hỏi tự soạn cho báo cáo thật: tests/bao_cao_that.json
    python src/report_qa.py ... --set vi      # báo cáo Việt Nam, hỏi tiếng Việt; --set mix: báo cáo Mỹ, hỏi tiếng Việt (tests/bao_cao_viet.json)
"""
import argparse
import json
import re
import shutil
import tempfile
from collections import Counter
from functools import lru_cache
from pathlib import Path

import torch
from rank_bm25 import BM25Okapi
from transformers import AutoModelForSeq2SeqLM, AutoModelForSequenceClassification, AutoTokenizer

from data import DATA, ROOT
from generator import Collator, ProgramGenerator, make_example, to_device
from pdf_report import normalize, parse_pdf
from pdf_vi import VIETNAMESE
from program import MATH_OPS, TABLE_OPS, execute, to_number
from rerank import score_pairs
from retrieve import tokenize
from train_translate import translate
from vietnam import spell_out, vn_numbers

TESTS = {"en": ROOT / "tests" / "bao_cao_that.json", "vi": ROOT / "tests" / "bao_cao_viet.json", "mix": ROOT / "tests" / "bao_cao_viet.json"}
RRF_K, BM25_WEIGHT = 10, 1.0           # chọn trên 30 câu valid của tests/bao_cao_that.json


def words_vi(text):
    """Từ khoá tiếng Việt: từng âm tiết và từng cặp âm tiết liền nhau, vì "lợi nhuận" khác "lợi" và "nhuận"."""
    w = re.findall(r"[^\W_]+", text.lower())
    return w + [f"{a}_{b}" for a, b in zip(w, w[1:]) if not (a + b).isdigit()]


def clean_question(question):
    return normalize(vn_numbers(spell_out(question)) if VIETNAMESE.search(question) else question)


class Report:
    """Một báo cáo đã sẵn sàng để hỏi. kwargs: xem parse_pdf (ocr, progress...)."""

    def __init__(self, source, name="", max_pages=None, **kwargs):
        self.name = name
        self.__dict__.update(parse_pdf(source, max_pages, **kwargs))
        self.words = words_vi if self.lang == "vi" else tokenize
        self.bm25 = BM25Okapi([self.words(x["text"]) or ["_"] for x in self.lines], k1=0.9, b=0.4)

    def other_language(self, question):
        """Hỏi khác thứ tiếng với báo cáo thì từ khoá không khớp được, phải để model đọc mọi dòng."""
        return bool(VIETNAMESE.search(question)) != (self.lang == "vi")

    def candidates(self, question, k):
        """k dòng khớp từ khoá nhất, tốt nhất trước."""
        s = self.bm25.get_scores(self.words(clean_question(question) if self.lang == "vi" else question))
        return [self.lines[i] for i in sorted(range(len(s)), key=lambda i: -s[i])[:k] if s[i] > 0]


# Cùng một chỉ tiêu, mỗi công ty Mỹ gọi một kiểu. Chỉ dùng cho câu hỏi được dịch từ tiếng Việt: người hỏi không biết báo cáo gọi thế nào
SYNONYMS = [g.split("|") for g in (
    "total net sales|total net revenue|total net revenues|total revenues|total revenue|total sales", "net sales|net revenue|net revenues|revenues|revenue", "net income|net earnings|net profit",
    "gross profit|gross margin", "income tax expense|provision for income taxes|income taxes", "total costs and expenses|total expenses|total operating expenses",
    "income before income taxes|earnings before income taxes|income before provision for income taxes", "operating income|income from operations|operating profit|operating earnings",
    "cost of sales|cost of goods sold|cost of revenue|cost of revenues", "marketable securities|short-term investments", "accounts receivable|trade receivables|receivables",
    "shareholders equity|stockholders equity|shareholders ' equity|stockholders ' equity|shareowners ' equity", "inventories|inventory", "research and development expense|research and development",
    "repurchases of common stock|common stock repurchases|common stock repurchased|share repurchases|treasury stock acquired", "accrued expenses|accrued liabilities", "goodwill")]
_SYNONYMS = {p: g for g in SYNONYMS for p in g}
_PHRASE = re.compile(r"(?<!\w)(" + "|".join(sorted(map(re.escape, _SYNONYMS), key=len, reverse=True)) + r")(?!\w)")


def in_words_of(report, question):
    """Đổi các chỉ tiêu trong câu hỏi sang cách gọi mà báo cáo này dùng làm tên dòng: hỏi "net revenue" trên báo cáo Apple thì thành "net sales"."""
    names = Counter(x["row"][0] for x in report.lines if x["row"])
    count = lambda p: sum(n for name, n in names.items() if re.search(rf"(?<!\w){re.escape(p)}(?!\w)", name))

    def swap(m):
        if count(m[1]):
            return m[1]
        best = max(_SYNONYMS[m[1]], key=count)
        return best if count(best) else m[1]
    return _PHRASE.sub(swap, question)


def same_figures(x):
    """Dấu nhận ra các dòng bảng lặp lại ở nhiều trang: cùng tên dòng và cùng con số đầu tiên."""
    if not x["row"]:
        return x["text"]
    nums = [v for v in (to_number(w) for c in x["row"][1:] for w in c.split()[:2]) if v is not None and abs(v) >= 100]
    return (x["row"][0].split(" : ")[-1], *nums[:1]) if nums else x["text"]


def find_lines(report, question, retriever, device, n_candidates=200, max_len=256, bm25_weight=BM25_WEIGHT):
    """list[(dòng, điểm model, thứ hạng BM25)] tốt nhất trước. retriever: (tokenizer, model) hoặc None (chỉ BM25).

    Model train trên từng trang của FinQA nên dễ nhầm khi có hàng nghìn dòng; gộp thứ hạng của nó với
    thứ hạng BM25 (reciprocal rank fusion) và bỏ dòng lặp lại ở trang khác.
    Câu hỏi khác thứ tiếng với báo cáo thì không có từ khoá chung, model phải đọc mọi dòng; hỏi tiếng Việt trên báo cáo tiếng Anh
    thì nên dịch câu hỏi trước (load_translator), đúng hơn và nhanh hơn.
    """
    other = retriever is not None and report.other_language(question)
    cands = report.lines if other else report.candidates(question, n_candidates)
    if not cands:
        return []
    if retriever is None:
        order = [(x, None, i) for i, x in enumerate(cands, 1)]
    else:
        tok, net = retriever
        scores = score_pairs(net, tok, [clean_question(question)] * len(cands), [x["text"] for x in cands], device, max_len)
        order = sorted(((x, s, i) for i, (x, s) in enumerate(zip(cands, scores), 1)), key=lambda r: -r[1])
        fused = {r[0]["id"]: 1 / (RRF_K + i) + (0 if other else bm25_weight / (RRF_K + r[2])) for i, r in enumerate(order, 1)}
        order.sort(key=lambda r: -fused[r[0]["id"]])
    seen, out = set(), []
    for r in order:
        key = same_figures(r[0])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return out


def compute(question, lines, generator, device, beam=4):
    """Sinh phép tính từ các dòng đã tìm. Trả về None nếu không tính được."""
    model, collate = generator
    lines = sorted(lines, key=lambda x: x["id"])
    table = [x["row"] for x in lines if x["row"]]
    ex = make_example(clean_question(question), [(x["text"], x["row"][0] if x["row"] else None) for x in lines])
    b = to_device(collate([ex]), device)
    for logp, prog in model.generate(b["enc"], b["span"], b["kind"], b["opts"], beam)[0]:
        answer, steps = execute(prog, table)
        if answer is not None:
            args = [a for op, x, y in prog for a in (x, y) if not a.startswith(("#", "const_")) and a != "none"]
            used = [x["id"] for x in lines if any(a in x["text"].split() or (x["row"] and a == x["row"][0]) for a in args)]
            return {"answer": answer, "program": prog, "steps": steps, "used": used, "confidence": round(float(torch.tensor(logp).exp()), 4)}
    return None


def load_retriever(path, device):
    return AutoTokenizer.from_pretrained(path), AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()


def load_translator(path, device):
    """Hàm dịch câu hỏi tiếng Việt sang tiếng Anh (src/train_translate.py)."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:      # SentencePiece trên Windows không mở được đường dẫn có dấu tiếng Việt
        for f in Path(path).iterdir():
            if f.suffix != ".safetensors":
                shutil.copy(f, tmp)
        tok = AutoTokenizer.from_pretrained(tmp)
    model = AutoModelForSeq2SeqLM.from_pretrained(path).to(device).eval()
    return lru_cache(256)(lambda question: translate(model, tok, [clean_question(question)], device)[0])


def load_generator(path, device):
    model, tok, info = ProgramGenerator.load(path, device)
    return (model, Collator(tok, info["max_len"])), info


def numbers_in(lines):
    return {abs(v) for x in lines for v in (to_number(w) for w in x["text"].split()) if v is not None}


def cached_ocr(path, reader):
    """Đọc chữ trang quét của một file cố định (báo cáo mẫu, bộ câu hỏi thử), nhớ kết quả ở <file>.ocr.json để lần sau khỏi đọc lại."""
    store = path.with_suffix(".ocr.json")
    pages = json.loads(store.read_text(encoding="utf-8")) if store.exists() else {}

    def read(page):
        n = str(pages.setdefault("#", 0) + 1)
        pages["#"] += 1
        if n not in pages:
            pages[n] = reader(page)
            store.write_text(json.dumps({k: v for k, v in pages.items() if k != "#"}, ensure_ascii=False), encoding="utf-8")
        return pages[n]
    return read


def close(a, b):
    return a is not None and not isinstance(a, str) and abs(a - b) <= max(1e-9, 5e-4 * abs(b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--retriever", help="bỏ trống = chỉ BM25")
    ap.add_argument("--generator")
    ap.add_argument("--translator", help="model dịch câu hỏi Việt sang Anh, cho --set mix")
    ap.add_argument("--candidates", type=int, default=200)
    ap.add_argument("--top_facts", type=int, default=5)
    ap.add_argument("--bm25_weight", type=float, default=BM25_WEIGHT)
    ap.add_argument("--set", default="en", choices=list(TESTS), help="bộ câu hỏi")
    ap.add_argument("--split", default="valid", choices=["valid", "test"], help="test (Coca-Cola): chỉ chấm một lần khi đã chốt mọi thứ")
    args = ap.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ret = load_retriever(args.retriever, device) if args.retriever else None
    gen = load_generator(args.generator, device)[0] if args.generator else None
    to_english = load_translator(args.translator, device) if args.translator else None
    hit = {1: 0, 3: 0, 5: 0}
    right, n, by = 0, 0, {}
    from ocr import Ocr
    reader = Ocr(device)
    for rep in json.loads(TESTS[args.set].read_text(encoding="utf-8")):
        if rep["split"] != args.split or rep.get("set", "en") != args.set:
            continue
        path = DATA / "reports" / rep["file"]
        report = Report(path, rep["name"], ocr=cached_ocr(path, reader.segments))
        for q in rep["questions"]:
            n += 1
            asked = in_words_of(report, to_english(q["question"])) if to_english and args.set == "mix" else q["question"]
            found = [x for x, _, _ in find_lines(report, asked, ret, device, args.candidates, bm25_weight=args.bm25_weight)]
            need = {abs(v) for v in q["numbers"]}
            for k in hit:
                hit[k] += need <= numbers_in(found[:k])
            r = compute(asked, found[: args.top_facts], gen, device) if gen else None
            ok = bool(r) and close(r["answer"], q["answer"])
            right += ok
            t = by.setdefault(q["kind"], [0, 0])
            t[0], t[1] = t[0] + ok, t[1] + 1
            print(f"{'ĐÚNG' if ok else 'sai ' if gen else '    '} dòng đúng ở top5: {'có   ' if need <= numbers_in(found[:5]) else 'KHÔNG'} | {q['question']}"
                  + (f" -> {r['answer']} (đúng: {q['answer']}) {r['program']}" if r else ""))
    print(f"\n{n} câu | đủ số cần thiết trong top-1/3/5: " + " / ".join(f"{hit[k] / n:.2f}" for k in hit)
          + (f" | đáp số đúng {right}/{n} | " + ", ".join(f"{k}: {a}/{b}" for k, (a, b) in by.items()) if gen else ""))


if __name__ == "__main__":
    main()
