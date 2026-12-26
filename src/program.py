"""Chương trình tính toán của FinQA: đọc, kiểm tra và thực thi.

Ví dụ: "subtract(5829, 5735), divide(#0, 5735)" -> 0.01639
    - #0 là kết quả của bước đầu tiên
    - const_100, const_m1... là hằng số
    - table_max(tên dòng, none)... tính trên mọi ô của một dòng bảng
Cách tính theo code/evaluate/evaluate.py của FinQA để điểm so được với bài báo.
"""
import math
import random
import re

MATH_OPS = ("add", "subtract", "multiply", "divide", "exp", "greater")
TABLE_OPS = ("table_max", "table_min", "table_sum", "table_average")
OPS = MATH_OPS + TABLE_OPS


def parse(program):
    """"add(1, 2), divide(#0, 3)" -> [("add", "1", "2"), ("divide", "#0", "3")]"""
    steps, rest = [], program.strip()
    while rest:
        m = re.match(r"(\w+)\((.*?), ([^,()]*)\)(?:, |$)", rest)
        if not m or m[1] not in (*OPS, "value"):          # value: phép tra một con số, dự án thêm vào
            raise ValueError(f"không đọc được chương trình: {program!r}")
        steps.append((m[1], m[2].strip(), m[3].strip()))
        rest = rest[m.end():]
    return steps


def to_text(steps):
    return ", ".join(f"{op}({a}, {b})" for op, a, b in steps)


def to_formula(steps):
    """Công thức cho người đọc: "(383285 - 394328) / 394328"."""
    done = []
    for op, a, b in steps:
        def arg(x):
            if x.startswith("#"):
                return done[int(x[1:])]
            return f"{to_number(x):g}" if x.startswith("const_") else x
        if op in TABLE_OPS:
            s = f"{ {'table_max': 'lớn nhất', 'table_min': 'nhỏ nhất', 'table_sum': 'tổng', 'table_average': 'trung bình'}[op]} của dòng \"{a}\""
        elif op == "value":
            s = a
        else:
            s = f"({arg(a)} { {'add': '+', 'subtract': '−', 'multiply': '×', 'divide': '÷', 'exp': '^', 'greater': '>'}[op]} {arg(b)})"
        done.append(s)
    last = done[-1]
    return last[1:-1] if last.startswith("(") else last


def to_number(text):
    """"1,234" -> 1234.0; "23.6%" -> 0.236; "const_m1" -> -1.0; không phải số -> None"""
    t = text.replace(",", "").strip()
    if t.startswith("const_"):
        t = t[6:].replace("m1", "-1")
    try:
        return float(t[:-1]) / 100 if t.endswith("%") else float(t)
    except ValueError:
        return None


def row_numbers(cells):
    """Mọi số của một dòng bảng; None nếu có ô không phải số."""
    out = [to_number(c.replace("$", "").strip().split("(")[0].strip()) for c in cells]
    return None if None in out else out


def execute(steps, table=()):
    """Trả về (kết quả cuối, [kết quả từng bước]). Chương trình không tính được thì kết quả là None."""
    rows, results = {r[0]: r[1:] for r in table}, []
    try:
        for op, a, b in steps:
            if op == "value":                       # tra một con số, dự án thêm vào, FinQA không có
                res = to_number(a)
            elif op in TABLE_OPS:
                nums = row_numbers(rows[a])
                res = {"table_max": max, "table_min": min, "table_sum": sum,
                       "table_average": lambda x: sum(x) / len(x)}[op](nums)
            else:
                x, y = (results[int(v[1:])] if v.startswith("#") else to_number(v) for v in (a, b))
                res = {"add": lambda: x + y, "subtract": lambda: x - y, "multiply": lambda: x * y,
                       "divide": lambda: x / y, "exp": lambda: x ** y,
                       "greater": lambda: "yes" if x > y else "no"}[op]()
            results.append(res)
        last = results[-1]
        return (last if isinstance(last, str) else round(last, 5)), results
    except (KeyError, IndexError, TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None, results


def same_program(pred, gold, trials=3):
    """Program accuracy của FinQA: hai chương trình tương đương về đại số. Thay số bằng số ngẫu nhiên rồi so kết quả."""
    leaf = lambda op, a: f"{op}({a})" if op in TABLE_OPS else a
    names = lambda p: {leaf(op, x) for op, a, b in p for x in ((a,) if op in TABLE_OPS else (a, b)) if not x.startswith("#")}
    if not names(pred) <= names(gold):
        return False

    def run(steps, val):
        res = []
        for op, a, b in steps:
            x, y = (res[int(v[1:])] if v.startswith("#") else val.get(leaf(op, v), 0.0) for v in (a, b))
            res.append(x if op in TABLE_OPS or op == "value" else {"add": x + y, "subtract": x - y, "multiply": x * y,
                       "divide": x / y if y else math.inf, "exp": abs(x) ** y, "greater": ("greater", x, y)}[op])
        return res[-1]

    rng = random.Random(0)
    for _ in range(trials):
        val = {n: rng.uniform(0.5, 2) for n in sorted(names(gold))}
        try:
            r, g = run(pred, val), run(gold, val)
        except (IndexError, TypeError, OverflowError):
            return False
        r, g = (v if isinstance(v, tuple) else (v,) for v in (r, g))
        if len(r) != len(g) or not all(x == y if isinstance(x, str) else math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-12) for x, y in zip(r, g)):
            return False
    return True


def same_answer(pred, gold):
    """Execution accuracy của FinQA: bằng nhau sau khi làm tròn 5 chữ số thập phân."""
    return pred is not None and pred == gold
