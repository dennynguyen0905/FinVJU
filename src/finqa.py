"""Đọc FinQA (câu hỏi trên báo cáo tài chính) và đổi về đúng dạng của FiQA.

Mỗi câu hỏi đi kèm một trang báo cáo. Ứng viên là mọi câu chữ và mọi dòng bảng của trang đó:
    [qid, [id dòng đúng], [id mọi dòng của trang]]
id dòng có dạng "ADI/2009/page_49.pdf#text_1" hoặc "...#table_2", nên các câu hỏi cùng trang dùng chung id.

Các bản ngôn ngữ (lang), câu nào cũng cùng dạng:
    en      gốc tiếng Anh
    vi      câu hỏi và báo cáo đều dịch sang tiếng Việt (src/translate_finqa.py)
    mix     hỏi tiếng Việt trên báo cáo tiếng Anh;  xmix: ngược lại
    native  báo cáo Việt Nam thật, câu hỏi tự sinh (src/make_vi_native.py)
"""
import json
import re
from functools import lru_cache

from rank_bm25 import BM25Okapi

from data import DATA
from retrieve import tokenize

FILES = {"train": "train", "valid": "dev", "test": "test"}
LANGS = ("en", "vi", "mix", "xmix", "native")


@lru_cache(maxsize=None)
def load_finqa(split, lang="en"):
    folder = {"en": "finqa", "native": "vi_native"}.get(lang, "finqa_vi")
    data = json.loads((DATA / folder / f"{FILES[split]}.json").read_text(encoding="utf-8"))
    if lang in ("en", "native"):
        return data
    out = []
    for e, v in zip(load_finqa(split), data, strict=True):
        assert e["id"] == v["id"]
        doc = lang in ("vi", "xmix")                                # báo cáo tiếng Việt
        qa = {**e["qa"], "question": e["qa"]["question"] if lang == "xmix" else v["question"], "program": v["program"] if doc else e["qa"]["program"]}
        out.append({**{k: (v if doc else e)[k] for k in ("pre_text", "post_text", "table")}, "id": f"{lang}:{e['id']}",
                    "filename": ("vi:" if doc else "") + e["filename"], "lang": "vi" if doc else "en", "qa": qa})
    return out


def row_to_text(header, row, lang="en"):
    """Đổi một dòng bảng thành câu, đúng mẫu của FinQA: "the <dòng> of <cột> is <ô> ;"; tiếng Việt: "<dòng> của <cột> là <ô> ;"."""
    form = "{r} của {h} là {c} ; " if lang == "vi" else "the {r} of {h} is {c} ; "
    s = (header[0] + " " if header[0] else "") + "".join(form.format(r=row[0], h=h, c=c) for h, c in zip(header[1:], row[1:]))
    return re.sub(r"\s+", " ", s).strip()


def page_lines(e):
    """dict khoá ("text_i" hoặc "table_i") -> nội dung, theo thứ tự trong trang."""
    lines = {f"text_{i}": t for i, t in enumerate(e["pre_text"] + e["post_text"])}
    lines.update({f"table_{i}": row_to_text(e["table"][0], r, e.get("lang", "en")) for i, r in enumerate(e["table"])})
    return lines  # giữ cả dòng chỉ có dấu câu: FinQA đánh dấu vài dòng như vậy là đáp án


def gold_lines(e):
    """Khoá các dòng chứng cứ. Vài nhãn FinQA ghi "text_-1", nghĩa là câu cuối cùng của trang."""
    n = len(e["pre_text"]) + len(e["post_text"])
    return [f"text_{n - 1}" if k == "text_-1" else k for k in e["qa"]["gold_inds"]]


def report_of(e):
    """"ADI/2009/page_49.pdf" -> "ADI/2009" (công ty và năm)."""
    return e["filename"].rsplit("/", 1)[0]


def as_ranking(split, scope="page", lang="en"):
    """(samples, qid2text, docid2text). scope="report": ứng viên là mọi trang của cùng báo cáo có trong FinQA."""
    data = load_finqa(split, lang)
    pages, docid2text = {}, {}
    for e in data:
        if e["filename"] not in pages.setdefault(report_of(e), {}):
            lines = {f"{e['filename']}#{k}": t for k, t in page_lines(e).items()}
            pages[report_of(e)][e["filename"]] = list(lines)
            docid2text.update(lines)
    samples = []
    for e in data:
        report = pages[report_of(e)]
        cands = report[e["filename"]] if scope == "page" else [d for p in report.values() for d in p]
        samples.append([e["id"], [f"{e['filename']}#{k}" for k in gold_lines(e)], cands])
    return samples, {e["id"]: e["qa"]["question"] for e in data}, docid2text


def bm25_rankings(samples, qid2text, docid2text):
    """Mốc BM25: xếp các dòng theo từ khoá trùng với câu hỏi."""
    cache, out = {}, {}
    for qid, _, cands in samples:
        key = (cands[0], len(cands))
        if key not in cache:
            cache[key] = BM25Okapi([tokenize(docid2text[c]) or ["_"] for c in cands], k1=0.9, b=0.4)
        s = cache[key].get_scores(tokenize(qid2text[qid]))
        out[qid] = [cands[i] for i in sorted(range(len(cands)), key=lambda i: -s[i])]
    return out
