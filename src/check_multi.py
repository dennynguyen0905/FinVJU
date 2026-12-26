"""Kiểm dữ liệu nhiều ngôn ngữ trước khi train: số có còn đủ, phép tính có viết lại và tính lại được không.

    python src/check_multi.py      # thoát với mã 1 nếu một bản ngôn ngữ mất quá 30% câu (câu lỗi lẻ tẻ thì bước tạo dữ liệu train tự bỏ)
"""
import re
import sys

from finqa import LANGS, gold_lines, load_finqa, page_lines
from generator import CONSTS
from program import TABLE_OPS, execute, parse, same_answer


def problems(e):
    """Lỗi của một câu; danh sách rỗng là dùng được."""
    steps, lines = parse(e["qa"]["program"]), page_lines(e)
    gold = gold_lines(e)
    if any(k not in lines for k in gold):
        return ["thiếu dòng đúng"]
    words = set((" ".join(lines[k] for k in gold) + " " + e["qa"]["question"]).split())
    rows = {r[0] for r in e["table"]}
    out = [f"mất {a}" for op, a, b in steps for a in ((a,) if op in (*TABLE_OPS, "value") else (a, b))
           if not a.startswith("#") and a not in CONSTS and (a not in rows if op in TABLE_OPS else a not in words)]
    if not same_answer(execute(steps, e["table"])[0], e["qa"]["exe_ans"]):
        out.append("đáp số khác")
    return out


def main():
    bad = False
    for lang in LANGS:
        for split in ("train", "valid"):
            data = load_finqa(split, lang)
            errors = {e["id"]: p for e in data if (p := problems(e))}
            vi = sum(bool(re.search(r"[ăâđêôơưáàảãạéèẻẽẹíìỉĩịóòỏõọúùủũụýỳỷỹỵ]", e["qa"]["question"])) for e in data)
            print(f"{lang:7}{split:6} {len(data)} câu | hỏi có dấu tiếng Việt {vi / len(data):.1%} | có lỗi {len(errors) / len(data):.1%} {list(errors.items())[:3]}")
            base = 0.0 if lang == "native" else BASE.setdefault(split, len(errors) / len(data))
            bad |= len(errors) / len(data) > base + 0.3 or (lang in ("vi", "mix", "native") and vi < 0.8 * len(data))
    if bad:
        sys.exit("dữ liệu hỏng quá nhiều, không train")


BASE = {}

if __name__ == "__main__":
    main()
