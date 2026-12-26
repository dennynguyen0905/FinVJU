"""Sinh câu hỏi có đáp án từ báo cáo tài chính Việt Nam thật, ghi theo đúng dạng của FinQA.

    python src/make_vi_native.py            # đọc data/vifinqa/, ghi data/vi_native/{train,dev,test}.json
    python src/make_vi_native.py --labels   # ghi src/vi_labels.json: tên chỉ tiêu và cặp từ hay gặp, dùng để sửa dấu chữ OCR đọc sai

Nguồn: bộ ViFinQA (1.973 báo cáo của 100 công ty niêm yết, đã OCR; văn bản gốc của TiniX AI, CC BY-NC 4.0, chỉ dùng phi thương mại).
Bộ này không có đáp án, nên câu hỏi ở đây do dự án tự sinh theo mẫu từ các dòng bảng, đáp số tính bằng src/program.py.
Chia theo công ty: 80 train, 10 dev, 10 test, không công ty nào nằm ở hai tập.
"""
import argparse
import csv
import json
import random
import re
from collections import Counter
from difflib import SequenceMatcher
from html import unescape

from data import DATA, ROOT
from finqa import FILES
from pdf_report import normalize
from program import execute, to_text
from vietnam import ITEMS, RATIOS, SKIP_COLUMN, VN_CELL, clean_label, plain, vn_cell, vn_numbers, year_column

SRC, OUT = DATA / "vifinqa", DATA / "vi_native"
STATEMENTS = {"B01": "cân đối kế toán", "B02": "kết quả hoạt động kinh doanh", "B03": "lưu chuyển tiền tệ"}
UNIT = re.compile(r"(?:đơn vị(?: tính)?|đvt)\s*:?\s*(triệu đồng|triệu vnd|nghìn đồng|ngàn đồng|tỷ đồng|vnd|đồng|vnđ)", re.I)


# ---------- đọc bảng ----------

def grid(html):
    """Bảng HTML thành lưới ô, trải các ô gộp ra."""
    rows, carry = [], {}
    for tr in re.findall(r"<tr[^>]*>(.*?)</tr>", html, re.S):
        row, col = [], 0
        def fill():
            nonlocal col
            while carry.get(col, (0, ""))[0] > 0:
                n, text = carry[col]
                carry[col] = (n - 1, text)
                row.append(text)
                col += 1
        for attrs, text in re.findall(r"<t[dh]([^>]*)>(.*?)</t[dh]>", tr, re.S):
            fill()
            span = lambda k: min(20, int((re.search(rf'{k}="(\d+)"', attrs) or [0, 1])[1]))
            text = re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", text))).strip()
            for _ in range(span("colspan")):
                row.append(text)
                if span("rowspan") > 1:
                    carry[col] = (span("rowspan") - 1, text)
                col += 1
        fill()
        rows.append(row)
    return rows


def is_value(c):
    return bool(VN_CELL.match(c)) and bool(re.search(r"\d", c))


def read_table(html, year):
    """{"header", "rows": [(mã số, tên dòng, [ô])]} hoặc None nếu không phải bảng số liệu có tên cột rõ ràng."""
    g = grid(html)
    width = Counter(map(len, g)).most_common(1)[0][0] if g else 0
    g = [r for r in g if len(r) == width]
    if width < 2 or len(g) < 3:
        return None
    big = lambda c: is_value(c) and (len(re.sub(r"\D", "", c)) >= 4 or "%" in c)
    first = next((i for i, r in enumerate(g) if any(big(c) for c in r[1:])), None)
    if not first or first > 4:                                       # không có hàng tiêu đề
        return None
    titles = [r for r in g[:first] if len({c for c in r if c}) > 1]     # hàng chỉ có một chữ trải hết bảng là tên mục, không phải tên cột
    if not titles:
        return None
    names = [" ".join(dict.fromkeys(c for c in col if c and not UNIT.search(c))) for col in zip(*titles)]
    body = g[first:]
    code = next((i for i in range(min(3, width)) if re.match(r"mã", names[i], re.I)), None)
    words = [sum(bool(re.search(r"[^\W\d]{2}", r[i])) for r in body) for i in range(width)]
    label = max(range(min(3, width)), key=lambda i: words[i])
    cols = [i for i in range(width) if i not in (label, code) and not SKIP_COLUMN.match(names[i].strip()) and names[i]
            and sum(is_value(r[i]) or r[i] in ("", "-") for r in body) >= 0.8 * len(body) and any(big(r[i]) for r in body)]
    if not 1 <= len(cols) <= 6 or words[label] < 0.7 * len(body):
        return None
    header = [year_column(names[i], year) for i in cols]
    if len(set(header)) < len(header):
        return None
    rows = [(r[code].strip().zfill(2) if code is not None else "", clean_label(r[label]), [r[i] for i in cols]) for r in body
            if re.search(r"[^\W\d]{2}", r[label]) and any(is_value(r[i]) for i in cols) and len(r[label]) < 160]
    return {"header": header, "rows": rows, "coded": code is not None} if len(rows) >= 2 else None


def read_report(path, year):
    """(bảng chính theo mẫu B01/B02/B03, các bảng thuyết minh, các câu chữ)."""
    text = path.read_text(encoding="utf-8", errors="replace")
    main, notes, unit = {}, [], ""
    for m in re.finditer(r"<table.*?</table>", text, re.S):
        before = text[max(0, m.start() - 400):m.start()].rsplit("</table>", 1)[-1]
        t = read_table(m[0], year)
        if not t:
            continue
        found = UNIT.findall(before + m[0][:400]) or re.findall(r"triệu đồng|triệu vnđ|triệu vnd|nghìn đồng|vnđ|vnd", m[0][:600], re.I)
        unit = found[-1].lower() if found else unit
        t["unit"] = unit
        title = plain(before)
        kind = next((k for k, name in STATEMENTS.items() if plain(name) in title), None)
        if kind and t["coded"]:
            old = main.get(kind)
            if old and old["header"] == t["header"]:
                old["rows"] += t["rows"]                             # bảng bị ngắt sang trang sau
            elif not old:
                main[kind] = t
        else:
            notes.append(t)
    prose = re.sub(r"<table.*?</table>|===== PAGE \d+ =====", "\n\n", text, flags=re.S)
    sents = [re.sub(r"\s+", " ", s).strip() for p in prose.split("\n\n") for s in re.split(r"(?<=[^\W\d][.;])\s+(?=[A-ZĐ])", p)]
    return main, notes, [s for s in sents if 40 < len(s) < 500 and len(re.findall(r"[^\W\d]{2,}", s)) >= 7]


# ---------- sinh câu hỏi ----------

LOOKUP = ["{x} {t} là bao nhiêu?", "{x} của {c} {t} là bao nhiêu?", "{t}, {x} là bao nhiêu?", "{x} {t} là bao nhiêu {u}?",
          "cho biết {x} {t}", "{x} {t} đạt bao nhiêu?", "{t} {c} có {x} là bao nhiêu {u}?", "{x} {t}?"]
CHANGE = ["{x} {t} tăng hay giảm bao nhiêu so với {t0}?", "chênh lệch {x} giữa {t} và {t0} là bao nhiêu?",
          "{x} của {c} thay đổi bao nhiêu từ {t0} đến {t}?", "{x} {t} tăng bao nhiêu {u} so với {t0}?"]
GROWTH = ["{x} {t} tăng bao nhiêu % so với {t0}?", "tốc độ tăng trưởng {x} {t} so với {t0} là bao nhiêu?", "{x} của {c} thay đổi bao nhiêu phần trăm từ {t0} đến {t}?",
          "tỷ lệ tăng giảm {x} {t} so với {t0} là bao nhiêu %?", "tăng trưởng {x} {t} là bao nhiêu phần trăm?"]
SHARE = ["{x} chiếm bao nhiêu phần trăm {y} {t}?", "tỷ lệ {x} trên {y} {t} là bao nhiêu?", "{t}, {x} bằng bao nhiêu % {y}?", "{x} so với {y} {t} là bao nhiêu %?"]
NAMED = ["{x} {t} là bao nhiêu?", "{x} của {c} {t} là bao nhiêu?", "tính {x} {t}"]
SUM = ["tổng {x} và {y} {t} là bao nhiêu?", "{x} cộng {y} {t} là bao nhiêu {u}?"]
MEAN = ["{x} bình quân của {t} và {t0} là bao nhiêu?", "trung bình {x} {t} và {t0} là bao nhiêu?"]


def when(header, rng, stock):
    """Cách người dùng gọi một cột: "số cuối năm 2023" -> "cuối năm 2023", "tại ngày 31/12/2023"..."""
    years = re.findall(r"(?:19|20)\d\d", header)
    if not years:
        return header
    y = years[-1]                                                    # "số đầu năm 2023 ( cuối năm 2022 )" -> 2022
    if stock or re.search(r"cuối|đầu|31/12", header):
        return rng.choice([f"cuối năm {y}", f"năm {y}", f"tại ngày 31/12/{y}", f"đến cuối năm {y}"])
    return rng.choice([f"năm {y}", f"năm {y}", f"trong năm {y}"])


def build(table, kind, extra, meta, rng, n):
    """n câu hỏi trên một bảng. extra: dòng của bảng khác và câu chữ trong cùng báo cáo, để làm dòng sai."""
    unit = table["unit"]
    head = [f"( đơn vị : {unit} )" if unit else "", *(normalize(h) for h in table["header"])]
    rows, items = [], {}
    for code, label, cells in table["rows"]:
        name = normalize(label)
        rows.append([name, *(vn_cell(c) for c in cells)])
        ways = ITEMS.get((kind, code)) if kind else None
        if ways and max(SequenceMatcher(None, plain(w), plain(label)).ratio() for w in ways) > 0.6:
            items.setdefault((kind, code), len(rows) - 1)
    dup = {k for k, c in Counter(r[0] for r in rows).items() if c > 1}
    value = lambda i, j: rows[i][j + 1].split()[0]
    has = lambda i, j: re.fullmatch(r"-?\d+(?:\.\d+)?%?", value(i, j)) and value(i, j).strip("-0.%")
    code_of = {i: k for k, i in items.items()}
    good = [i for i in range(len(rows)) if rows[i][0] not in dup and len(rows[i][0]) > 3 and not re.match(r"tổng cộng$|cộng$|trong đó|khác$|số (?:cuối|đầu)", rows[i][0])]
    if not good:
        return []
    call = lambda i: rng.choice(ITEMS[code_of[i]]) if i in code_of and rng.random() < 0.8 else rows[i][0]
    pick = lambda: rng.choice([i for i in good if i in code_of] or good) if rng.random() < 0.7 else rng.choice(good)
    stock = kind == "B01"
    cols = range(len(head) - 1)
    pair = next(((a, b) for a in cols for b in cols for ya, yb in [(re.findall(r"20\d\d", head[a + 1]), re.findall(r"20\d\d", head[b + 1]))]
                 if ya and yb and int(ya[-1]) == int(yb[-1]) + 1 and re.sub(r"\d", "", head[a + 1])[:3] in re.sub(r"\d", "", head[a + 1])), None)
    lines = [*extra]
    out, seen = [], set()
    for _ in range(n * 6):
        if len(out) >= n:
            break
        what, i, j = rng.choices(["lookup", "change", "growth", "share", "named", "sum", "mean"], [40, 12, 18, 12, 10, 5, 3])[0], pick(), rng.choice(cols)
        y = ""
        if what in ("change", "growth", "mean"):
            if not pair or not (has(i, pair[0]) and has(i, pair[1])) or "%" in value(i, 0):
                continue
            a, b = value(i, pair[0]), value(i, pair[1])
            used, x = [i], call(i)
            t, t0 = (re.sub("^trong ", "", when(head[k + 1], rng, stock)) for k in pair)
            steps = {"change": [("subtract", a, b)], "growth": [("subtract", a, b), ("divide", "#0", b)],
                     "mean": [("add", a, b), ("divide", "#0", "const_2")]}[what]
            form = rng.choice({"change": CHANGE, "growth": GROWTH, "mean": MEAN}[what])
        else:
            t, t0 = when(head[j + 1], rng, stock), ""
            if what == "lookup":
                if not has(i, j):
                    continue
                used, x, steps, form = [i], call(i), [("value", value(i, j), "none")], rng.choice(LOOKUP)
            elif what == "named":
                opts = [r for r in RATIOS if r[1] in items and r[2] in items]
                if not opts:
                    continue
                ways, p, q = rng.choice(opts)
                used, x, form = [items[p], items[q]], rng.choice(ways), rng.choice(NAMED)
            else:
                k = pick()
                if k == i or "%" in value(i, j) or "%" in value(k, j):
                    continue
                used, x, y, form = [i, k], call(i), call(k), rng.choice(SHARE if what == "share" else SUM)
            if what in ("named", "share", "sum"):
                if not all(has(u, j) for u in used):
                    continue
                steps = [("add" if what == "sum" else "divide", value(used[0], j), value(used[1], j))]
        company = rng.choice(meta["names"])
        q = form.format(x=x, y=y, t=t, t0=t0, c=company, u=rng.choice(["đồng", "tỷ đồng", "triệu đồng"]))
        answer = execute(steps, rows)[0]
        if q in seen or answer is None:
            continue
        seen.add(q)
        out.append({"id": f"native:{meta['doc']}:{kind or 'note'}{meta['n']}-{len(out)}", "filename": f"native/{meta['doc']}/{kind or 'note'}{meta['n']}", "lang": "vi",
                    "pre_text": [], "post_text": lines, "table": [head, *rows], "kind": what,
                    "qa": {"question": normalize(vn_numbers(q)), "program": to_text(steps), "gold_inds": {f"table_{u + 1}": "" for u in dict.fromkeys(used)}, "exe_ans": answer}})
    return out


def report_examples(path, names, rng):
    """Vài câu hỏi trên một báo cáo."""
    year = int(path.parts[-3]) if path.parts[-3].isdigit() else None
    main, notes, sents = read_report(path, year)
    from finqa import row_to_text
    def as_lines(t):
        return [row_to_text([f"( đơn vị : {t['unit']} )" if t["unit"] else "", *(normalize(h) for h in t["header"])],
                            [normalize(l), *(vn_cell(c) for c in cs)], "vi") for _, l, cs in t["rows"]]
    out, n = [], 0
    chosen = [(k, t, 3) for k, t in main.items()] + [(None, t, 1) for t in rng.sample(notes, min(2, len(notes)))]
    for kind, table, k in chosen:
        others = [t for t in [*main.values(), *notes] if t is not table]
        extra = [l for t in rng.sample(others, min(3, len(others))) for l in as_lines(t)[:8]]
        extra += [normalize(vn_numbers(s)) for s in rng.sample(sents, min(6, len(sents)))]
        n += 1
        out += build({**table, "rows": table["rows"][:90]}, kind, extra, {"doc": path.parent.name, "n": n, "names": names}, rng, k)
    return out


def split_companies(tickers, seed):
    """{mã công ty: tập}. Bộ đầy đủ có 100 công ty; thiếu vài công ty thì cách chia sẽ khác."""
    tickers = sorted(tickers)
    random.Random(seed).shuffle(tickers)
    k = max(1, len(tickers) // 10)
    return {t: "valid" if i < k else "test" if i < 2 * k else "train" for i, t in enumerate(tickers)}


def common_labels(docs, least=6):
    """Tên chỉ tiêu có ở ít nhất `least` công ty: {tên không dấu: cách viết có dấu gặp nhiều nhất}."""
    seen, who = {}, {}
    for d in docs:
        main, notes, _ = read_report(d, None)
        for t in [*main.values(), *notes]:
            for _, label, _ in t["rows"]:
                if label.isupper():                                  # chữ in hoa hay bị OCR sai dấu, ví dụ "NỘ PHẢI TRẢ"
                    continue
                label = re.sub(r"\s+", " ", re.sub(r"\([^)]*\)?", " ", label)).strip(" .:;-").lower()
                if 5 < len(label) < 110:
                    seen.setdefault(plain(label), Counter())[label] += 1
                    who.setdefault(plain(label), set()).add(d.parts[-4])
    known = {plain(w): w.lower() for ways in ITEMS.values() for w in ways if len(w) > 5}
    return {**{k: seen[k].most_common(1)[0][0] for k in sorted(seen) if len(who[k]) >= least}, **known}


def common_pairs(docs, least=40, share=0.86):
    """Hai từ liền nhau gần như luôn viết một kiểu: {"co dinh": "cố định"}. Chỉ giữ cặp có cách viết chiếm ít nhất `share`."""
    seen = {}
    for d in docs:
        text = re.sub(r"<[^>]+>|=====.*", " | ", d.read_text(encoding="utf-8", errors="replace")).lower()
        for part in re.split(r"[^\w\s]+|\d+", text):
            words = part.split()
            for a, b in zip(words, words[1:]):
                seen.setdefault(f"{plain(a)} {plain(b)}", Counter())[f"{a} {b}"] += 1
    out = {}
    for k in sorted(seen):
        (best, n), total = seen[k].most_common(1)[0], sum(seen[k].values())
        if n >= least and n >= share * total and len(k.split()) == 2 and best != k:
            out[k] = best
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--show", type=int, default=0, help="in N câu ngẫu nhiên để xem, không ghi file")
    args = ap.parse_args()
    companies = {r["Mã CK"].strip(): r["Tên công ty"].strip() for r in csv.DictReader(open(SRC / "code_stock.csv", encoding="utf-8-sig"))}
    docs = sorted((SRC / "financial_statements").glob("*/*/*/*.txt"))
    if args.labels:
        words = {"labels": common_labels(docs), "pairs": common_pairs(docs)}
        (ROOT / "src" / "vi_labels.json").write_text(json.dumps(words, ensure_ascii=False, indent=0), encoding="utf-8")
        return print(f"{len(words['labels'])} tên chỉ tiêu, {len(words['pairs'])} cặp từ, lấy từ {len(docs)} báo cáo -> src/vi_labels.json")
    split_of = split_companies({d.parts[-4] for d in docs}, args.seed)
    data = {"train": [], "valid": [], "test": []}
    for d in docs:
        t = d.parts[-4]
        name = companies.get(t, t)
        short = re.sub(r"^(?:CTCP|Công ty Cổ phần|Tổng Công ty|Ngân hàng TMCP)\s+", "", name, flags=re.I)
        data[split_of[t]] += report_examples(d, ["công ty", "công ty", t, name, short], random.Random(f"{args.seed}{d.parent.name}"))
    for s, most in (("train", 8000), ("valid", 600), ("test", 600)):
        random.Random(1).shuffle(data[s])
        data[s] = data[s][:most]
    for s, ex in data.items():
        print(f"{s}: {len(ex)} câu, {dict(Counter(e['kind'] for e in ex))}")
    if args.show:
        for e in random.Random(2).sample([e for d in data.values() for e in d], args.show):
            print(f"\n[{e['kind']}] {e['qa']['question']}\n   {e['qa']['program']} = {e['qa']['exe_ans']}")
            for g in e["qa"]["gold_inds"]:
                print("   ", e["table"][0], e["table"][int(g[6:])])
        return
    OUT.mkdir(parents=True, exist_ok=True)
    for s, ex in data.items():
        (OUT / f"{FILES[s]}.json").write_text(json.dumps(ex, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
