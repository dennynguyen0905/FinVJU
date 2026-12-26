"""Dựng dòng có thể tìm được từ báo cáo tài chính tiếng Việt (chữ thật hoặc chữ do src/ocr.py đọc).

Cùng đầu ra với src/pdf_report.py. Khác báo cáo tiếng Anh ở: cột "Mã số" và "Thuyết minh" không phải số liệu, số viết "1.234.567",
tên cột "Năm nay", "Số đầu năm" cần kèm năm, tên dòng dài thường bị ngắt xuống dòng.
"""
import json
import re
from collections import Counter

from data import ROOT
from finqa import row_to_text
from vietnam import VN_CELL, clean_label, plain, vn_cell, vn_numbers, year_column

LETTERS = r"[^\W\d_]"
VIETNAMESE = re.compile("[ăđơư\u1ea0-\u1ef9]", re.I)                  # chữ chỉ có trong tiếng Việt
MONEY = r"(?:(?:triệu|nghìn|ngàn|tỷ)\s+(?:đồng|vnđ|vnd)|vnđ|vnd|đồng(?: việt nam)?)"
UNIT = re.compile(rf"^\(?\s*(?:(?:đơn vị(?: tính)?|đvt)\s*[:;.]?\s*)?({MONEY})\s*\)?$", re.I)
UNIT_IN = re.compile(rf"(?:đơn vị(?: tính)?|đvt)\s*[:;.]?\s*({MONEY})", re.I)
CODE_HEAD = {"ma", "so", "thuyet", "minh", "tm"}                      # các chữ của tiêu đề cột "Mã số", "Thuyết minh"
NOT_HEADER = re.compile(r"^mau (?:so )?b ?\d|ban hanh theo|thong tu so|bo truong|b[oa] tai chinh")        # so trên chữ không dấu
_WORDS = json.loads((ROOT / "src" / "vi_labels.json").read_text(encoding="utf-8"))      # make_vi_native.py --labels
LABELS, PAIRS = _WORDS["labels"], _WORDS["pairs"]                      # chữ không dấu -> chữ đúng dấu


def is_vietnamese(texts):
    text = " ".join(texts)
    return len(VIETNAMESE.findall(text)) > 0.02 * max(1, len(re.findall(LETTERS, text)))


def _swap(s):
    """Báo cáo viết số kiểu "1,234.5": đổi sang kiểu Việt Nam để phần sau chỉ phải xử lý một kiểu."""
    return re.sub(r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+\.\d{1,2}(?!\d|\.)", lambda m: m[0].translate(str.maketrans(",.", ".,")), s)


def _value(c):
    return bool(VN_CELL.match(c)) and bool(re.search(r"\d", c))


def _cell(c):
    """Ô số liệu, kể cả số OCR đọc hỏng như "724.83.485.185" (sau này ghi là "-" chứ không đoán)."""
    return bool(VN_CELL.match(c)) or bool(re.fullmatch(r"\(?\s*-?\s*\d[\d.,\s]{4,}\)?", c))


def _text(ln):
    return " ".join(c[4] for c in ln["cells"])


def report_year(pages):
    years = Counter(y for p in pages[:20] for ln in p for y in re.findall(r"31(?:/12/| tháng 12 năm )((?:19|20)\d\d)", _text(ln)))
    often = [int(y) for y, n in years.items() if n >= max(1, 0.2 * max(years.values()))]
    return max(often) if often else None


def _join_numbering(lines):
    """OCR tách riêng số thứ tự đầu dòng ("1." | "Nợ ngắn hạn"): nối lại với tên dòng, nếu không cả dòng bị coi là câu chữ."""
    out = []
    for ln in lines:
        c = ln["cells"]
        if len(c) > 1 and re.fullmatch(r"(?:\d{1,2}|[IVX]{1,4}|[A-Za-zĐđ])[.)]|[-+*•]", c[0][4].strip()) and c[1][0] - c[0][2] < 45 and re.search(rf"{LETTERS}{{2}}", c[1][4]):
            ln = {**ln, "cells": [[*_box(c[:2]), f"{c[0][4].strip()} {c[1][4]}"], *c[2:]]}
        out.append(ln)
    return out


def _take_codes(lines):
    """Tách ô mã số và số thuyết minh ra khỏi các dòng của một trang, dựa vào vị trí tiêu đề của hai cột đó."""
    spans = []
    for ln in lines:
        for c in ln["cells"]:
            words = plain(c[4]).split()
            if words and set(words) <= CODE_HEAD and words != ["so"]:
                spans.append((c[0] - 6, c[2] + 6))
    if not spans:
        return lines
    out = []
    for ln in lines:
        code, keep = "", []
        for c in ln["cells"]:
            mid = (c[0] + c[2]) / 2
            short = len(c[4]) <= 22 and not re.search(r"\d{1,3}(?:\.\d{3})+", c[4]) and not re.search(rf"{LETTERS}{{4}}", c[4])
            if any(a <= mid <= b for a, b in spans) and (short or set(plain(c[4]).split()) <= CODE_HEAD):
                m = re.match(r"\d{2,3}(?=[a-z]?\b)", c[4])
                code = code or (m[0] if m else "")
            else:
                keep.append(c)
        if keep and (m := re.match(rf"(\d{{2,3}})\s+(?={LETTERS})", keep[0][4])) and keep[0][0] <= spans[0][1]:       # "100 A. TÀI SẢN" dính liền
            code = code or m[1]
            keep[0] = [*keep[0][:4], keep[0][4][m.end():]]
        if keep:
            out.append({**ln, "cells": keep, "code": code})
    return out


def _join_middle(lines):
    """Tên dòng dài hai hàng mà con số nằm giữa hai hàng đó: gộp lại thành một dòng."""
    out, i = [], 0
    label = lambda ln: len(ln["cells"]) == 1 and re.search(rf"{LETTERS}{{2}}|\d\s*=", ln["cells"][0][4])
    while i < len(lines):
        ln = lines[i]
        if all(VN_CELL.match(c[4]) for c in ln["cells"]) and any(re.search(r"\d\.\d{3}", c[4]) for c in ln["cells"]):
            up = out[-1] if out and label(out[-1]) and out[-1]["cells"][0][2] < ln["cells"][0][0] and out[-1]["y1"] - ln["y0"] > 0.2 * ln["h"] else None
            nxt = lines[i + 1] if i + 1 < len(lines) else None
            down = nxt if nxt and label(nxt) and nxt["cells"][0][2] < ln["cells"][0][0] and ln["y1"] - nxt["y0"] > 0.2 * ln["h"] else None
            if up or down:
                parts = [p["cells"][0] for p in (up, down) if p]
                name = [*_box(parts), " ".join(p[4] for p in parts)]
                if up:
                    out.pop()
                i += bool(down)
                ln = {**ln, "cells": [name, *ln["cells"]], "y0": min(name[1], ln["y0"]), "y1": max(name[3], ln["y1"]),
                      "code": ln.get("code") or next((p.get("code") for p in (up, down) if p and p.get("code")), "")}
        out.append(ln)
        i += 1
    return out


def _is_row(ln):
    c = ln["cells"]
    return len(c) >= 2 and bool(re.search(rf"{LETTERS}{{2}}|\d+\s*=", c[0][4])) and all(_cell(x[4]) for x in c[1:]) \
        and any(_value(x[4]) for x in c[1:]) and len(c[0][4]) < 170


def _columns(rows):
    """Gom mép phải của các ô số thành cột."""
    cols = []
    for x0, x1 in sorted(((c[0], c[2]) for r in rows for c in r["cells"][1:]), key=lambda p: p[1]):
        if cols and x1 - cols[-1][1] < 14:
            cols[-1] = [min(cols[-1][0], x0), max(cols[-1][1], x1)]
        else:
            cols.append([x0, x1])
    return cols


def _header(above, cols):
    """(tên từng cột, đơn vị) lấy từ các dòng ngay trên bảng; above: từ gần đến xa."""
    names, unit, used = [[] for _ in cols], "", 0
    for ln in above[:7]:
        if _is_row(ln) or any(re.search(r"\d\.\d{3}\.\d", c[4]) for c in ln["cells"]):
            break
        right = [c for c in ln["cells"] if c[2] > cols[0][0] - 8]
        for c in ln["cells"]:
            if m := UNIT.match(c[4]) or UNIT_IN.search(c[4]):
                unit = unit or m[1].lower()
        right = [c for c in right if not UNIT.match(c[4])]
        if not right:
            if used and len(_text(ln)) > 25:
                break
            continue
        if NOT_HEADER.search(plain(_text(ln))) or (len(ln["cells"]) == 1 and len(ln["cells"][0][4]) > 70):       # đầu trang, câu chữ
            break
        for c in right:
            inside = [i for i, (a, b) in enumerate(cols) if min(b, c[2]) - max(a, c[0]) > 0.3 * min(b - a, c[2] - c[0])]
            if not inside and c[0] > cols[0][0] - 40:
                i = min(range(len(cols)), key=lambda i: abs(sum(cols[i]) - c[0] - c[2]))
                inside = [i] if abs(sum(cols[i]) - c[0] - c[2]) < 90 else []
            if len(inside) > 1 and c[0] < cols[0][0] - 60:
                continue                                             # tên báo cáo chạy ngang trang
            if len(inside) > 1 and c[2] - c[0] < 1.2 * min(cols[i][1] - cols[i][0] for i in inside):     # cột rộng hẹp khác nhau
                inside = [min(inside, key=lambda i: abs(cols[i][1] - c[2]))]
            for i in inside:
                names[i].insert(0, c[4])
        used += 1
        if used and all(re.search(r"(?:19|20)\d\d|năm nay|năm trước|cuối|đầu", " ".join(n), re.I) for n in names):
            break
    names = [" ".join(n) for n in names]
    return [n if re.search(rf"{LETTERS}{{2}}|(?:19|20)\d\d", n) else "" for n in names], unit


def fix_accents(s):
    """Sửa dấu OCR đọc sai theo cặp từ: "tài sản cổ định" -> "tài sản cố định". Chỉ sửa khi hai từ không dấu khớp hoàn toàn."""
    parts = re.split(r"(\s+)", s)
    words = [i for i in range(0, len(parts), 2) if parts[i]]
    core = {i: re.fullmatch(rf"(\W*)({LETTERS}+)(\W*)", parts[i]) for i in words}
    for a, b in zip(words, words[1:]):
        if core[a] and core[b] and not core[a][3] and not core[b][1]:
            right = PAIRS.get(f"{plain(core[a][2])} {plain(core[b][2])}")
            for i, w in zip((a, b), right.split() if right else ()):
                old = core[i][2]
                if old.lower() != w and len(w) == len(old):
                    parts[i] = core[i][1] + "".join(n.upper() if o.isupper() else n for n, o in zip(w, old)) + core[i][3]
    return "".join(parts)


def _near(p):
    """Tên chỉ tiêu quen thuộc chỉ khác p đúng một chữ cái ("von chu so hau"); None nếu không có hoặc có hơn một."""
    if len(p) < 12 or re.search(r"\d", p):
        return None
    found = set()
    for k, v in LABELS.items():
        if len(k) == len(p) and sum(a != b for a, b in zip(k, p)) == 1:
            found.add(v)
    return found.pop() if len(found) == 1 else None


def _label(s):
    """Tên dòng gọn: bỏ số thứ tự, bỏ "(60 = 50 - 51)", "(mang sang trang sau)"; sửa dấu OCR đọc sai ở các chỉ tiêu hay gặp."""
    s = re.sub(r"\{\s*\d+[a-z]?\s*=[^}]*\}?|\(\s*\d+[a-z]?\s*=[^()]*(?:\([^()]*\)[^()]*)*\)?|\((?:mang|chuyển) sang (?:từ )?trang[^)]*\)?", " ", s)
    s = re.sub(r"\s+\d{3}$", "", s.strip())                          # mã số dính vào cuối tên
    s = clean_label(s)
    known = LABELS.get(plain(s)) or _near(plain(s))
    return s if not known or known == s.lower() else known[0].upper() + known[1:] if s[:1].isupper() else known


def _box(cells):
    return [round(f(c[i] for c in cells), 1) for i, f in enumerate((min, min, max, max))]


def _sentences(text):
    return [s.strip() for s in re.split(rf"(?<={LETTERS}[.;?!])\s+(?=[A-ZĐ\u00c0-\u00dd\u1ea0-\u1ef8])|(?<=\d\.)\s+(?=[A-ZĐ]{LETTERS})", text) if s.strip()]


def parse_pages(pages, normalize, scanned=()):
    """pages: các dòng nhìn thấy của từng trang (pdf_report._visual_lines); scanned: số các trang do OCR đọc.
    Trả về (danh sách dòng như pdf_report.parse_pdf, năm báo cáo)."""
    for n in scanned:
        for ln in pages[n - 1]:
            for c in ln["cells"]:
                c[4] = re.sub(r"\b([0-3]\d)([01]\d)((?:19|20)\d\d)\b", r"\1/\2/\3", fix_accents(c[4]))
    cells = [c for p in pages for ln in p for c in ln["cells"]]
    text = " ".join(c[4] for c in cells)
    if len(re.findall(r"\d,\d{3},\d{3}", text)) > len(re.findall(r"\d\.\d{3}\.\d{3}", text)):
        for c in cells:
            c[4] = _swap(c[4])
    year = report_year(pages)
    out, state = [], {"cols": [], "header": [], "unit": ""}
    for n, lines in enumerate(pages, 1):
        out += _page(lines, n, year, state, normalize)
    return out, year


def _page(lines, page_no, year, state, normalize):
    lines = _join_middle(_join_numbering(_take_codes(lines)))
    out, para = [], []
    flags = [_is_row(ln) for ln in lines]

    def flush():
        if para:
            raw = re.sub(r"\s+", " ", " ".join(_text(ln) for ln in para))
            for s in _sentences(raw):
                if len(re.findall(rf"{LETTERS}{{2,}}", s)) >= 4:
                    out.append({"page": page_no, "raw": s, "text": normalize(vn_numbers(s)), "box": _box([c for ln in para for c in ln["cells"]]),
                                "row": None, "header": None})
            para.clear()

    i = 0
    while i < len(lines):
        if not flags[i]:
            ln = lines[i]
            if para and (ln["y0"] - para[-1]["y1"] > 0.9 * max(ln["h"], 7) or re.match(r"(?:\(?[a-zđ\d]{1,3}[.)]|[-•–])\s", _text(ln))):
                flush()
            para.append(ln)
            i += 1
            continue
        # một bảng: các dòng số liên tiếp, cho phép xen vài dòng tên mục hoặc tên dòng bị ngắt
        j, last = i, i
        while j < len(lines) and j - last <= 4 and lines[j]["y0"] - lines[last]["y1"] < 60 and len(_text(lines[j])) < 170:
            if flags[j]:
                last = j
            j += 1
        block = list(range(i, last + 1))
        rows = [lines[k] for k in block if flags[k]]
        cols = _columns(rows)
        above = [lines[k] for k in range(i - 1, max(-1, i - 10), -1)]
        header, unit = _header(above, cols)
        same = len(state["cols"]) == len(cols) and all(abs(a[1] - b[1]) < 16 for a, b in zip(state["cols"], cols))
        if not any(header) and same:
            header = state["header"]                                 # bảng bị ngắt sang trang sau
        unit = unit or state["unit"]
        state.update(cols=cols, header=header, unit=unit)
        heading = [ln for ln in para if any(c[2] > cols[0][0] - 8 for c in ln["cells"]) and len(_text(ln)) < 90]
        pending = ""
        if lines[i - 1:i] and para and para[-1] is lines[i - 1] and para[-1] not in heading and lines[i]["y0"] - para[-1]["y1"] < 0.7 * lines[i]["h"]:
            pending = _text(para.pop())                              # nửa đầu của tên dòng đầu tiên
        para[:] = [ln for ln in para if ln not in heading]
        flush()
        names, sections = {}, {}                                    # sections: tên mục đứng riêng một dòng, ví dụ "Nguyên giá"
        for ln in reversed(above[:2]):
            if len(ln["cells"]) == 1 and ln["cells"][0][2] < cols[0][0] and 4 < len(_text(ln)) < 60:
                sections[block[0]] = _label(_text(ln))
        for k in block:                                              # tên đầy đủ của từng dòng số
            label = _text(lines[k]) if not flags[k] else _label(lines[k]["cells"][0][4])
            if not flags[k]:
                gap = lines[k]["y0"] - lines[k - 1]["y1"] if k > block[0] else 99
                following = next((_label(lines[m]["cells"][0][4]) for m in block if m > k and flags[m]), "")
                if label[:1].islower() and flags[k - 1] and gap < 0.7 * lines[k]["h"] and not following[:1].islower():
                    names[k - 1] += " " + label                      # phần tên tràn xuống dưới con số
                else:
                    pending = f"{pending} {label}".strip() if label[:1].islower() else label
                    if len(lines[k]["cells"]) == 1 and len(label) < 60:
                        sections[k] = _label(label)
                continue
            if pending and (label[:1].islower() or not re.search(rf"{LETTERS}{{2}}", label)):
                label = _label(f"{pending} {label if re.search(LETTERS, label) else ''}")
                sections.pop(k - 1, None)                            # đó là nửa đầu của tên dòng, không phải tên mục
            pending = ""
            names[k] = label
        names = {k: _label(v) for k, v in names.items() if re.search(rf"{LETTERS}{{2}}", v)}
        order, owner = list(names), ""
        labels = Counter(map(plain, names.values()))
        for n, k in enumerate(order):
            ln, name = lines[k], names[k]
            twin = any(0 <= m < len(order) and plain(names[order[m]]) == plain(name) for m in (n - 1, n + 1))       # "Hàng tồn kho" mục lớn và mục con
            if labels[plain(name)] == 1 or twin:
                full = owner = name
            elif re.match("nguyen gia|gia tri hao mon|gia tri khau hao", plain(name)):       # lặp lại dưới từng loại tài sản
                full = f"{name} {owner[:1].lower()}{owner[1:]}".strip()
            else:                                                    # "Số dư cuối năm" lặp lại dưới từng mục
                section = next((sections[m] for m in sorted(sections, reverse=True) if m <= k), "")
                full = f"{section} : {name}" if section else name
            vals = [""] * len(cols)
            for c in ln["cells"][1:]:
                vals[min(range(len(cols)), key=lambda i: abs(cols[i][1] - c[2]))] = c[4]
            keep = [n for n, c in enumerate(vals) if c]
            head = [f"( đơn vị : {unit} )" if unit else ""] + [normalize(year_column(header[n], year)) or f"cột {n + 1}" for n in keep]
            row = [normalize(full), *(vn_cell(vals[n]) if VN_CELL.match(vals[n]) else "-" for n in keep)]
            out.append({"page": page_no, "raw": "  |  ".join([full] + [vals[n] for n in keep]), "text": row_to_text(head, row, "vi"),
                        "box": _box(ln["cells"]), "row": row, "header": head, "raw_header": [header[n] for n in keep], "unit": unit})
        i = last + 1
    flush()
    return out
