"""Đọc báo cáo tài chính PDF thành từng dòng có thể tìm được: câu chữ và dòng bảng, kèm số trang và vị trí.

    python src/pdf_report.py bao_cao.pdf --page 31      # xem các dòng tách được ở một trang

Mỗi dòng có:
    text   nội dung viết theo kiểu FinQA (chữ thường, "298,085" -> "298085", "(5)" -> "-5 ( 5 )") để model đọc
    raw    nội dung gốc để hiện cho người dùng
    page   số trang trong file, box vị trí trên trang
    row    [tên dòng, ô 1, ô 2...] và header [chú thích đơn vị, cột 1, cột 2...] nếu là dòng bảng
Báo cáo tiếng Việt được dựng bảng ở src/pdf_vi.py. Trang dạng ảnh quét cần truyền thêm bộ đọc chữ (src/ocr.py).
"""
import argparse
import re
from collections import Counter

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

import pdf_vi
from finqa import row_to_text

NUM = r"\d[\d,]*(?:\.\d+)?|\.\d+"
CELL = re.compile(rf"^[$€£]?\s*[-–—(]?\s*[$€£]?\s*(?:{NUM})\s*\)?\s*%?\s*\)?$|^[$€£]?\s*[-–—]+\s*%?$")
YEAR = re.compile(r"\b(?:19|20)\d\d\b")
UNIT = re.compile(r"\(?[^().]*\b(?:in|and)\s+(?:millions|thousands|billions)\b[^()]*\)?", re.I)
MONTH = r"january|february|march|april|may|june|july|august|september|october|november|december"
CONSOLIDATED_STMT = re.compile(
    r"\b(?:condensed\s+)?consolidated\s+statements?\s+of\s+(?:operations|income|earnings|cash\s+flows?|financial\s+position)\b"
    r"|\b(?:condensed\s+)?consolidated\s+balance\s+sheets?\b", re.I)
NON_PRIMARY_STMT = re.compile(
    r"percentage of revenue|reclassifications?|before adoption|schedule ii\b|supplemental|report of independent|item 15\.|financial statement schedules", re.I)
SECTION_HEAD = re.compile(
    r"^(?:revenues?|net\s+(?:revenues?|sales)|cost\s+of\s+(?:revenues?|sales|goods\s+sold)"
    r"|costs?\s+and\s+expenses|operating\s+expenses|(?:non-?current|current)\s+(?:assets|liabilities)"
    r"|assets|liabilities(?:\s+and\s+(?:stock|share)holders['\u2019]?\s+equity)?"
    r"|(?:stock|share)holders['\u2019]?\s+equity|equity"
    r"|cash\s+flows?\s+from\s+(?:operating|investing|financing)\s+activities"
    r"|(?:operating|investing|financing)\s+activities)(?:\s*\(\d+\))?:?$", re.I)
DEPENDENT_SUBROW = re.compile(r"percent|%|change|margin|as adjusted|before adoption|basic|diluted", re.I)
GROUP_HEAD = re.compile(rf"{MONTH}|ended|three months|six months|nine months|twelve months|years?|quarters?|as of", re.I)


class ReportError(Exception):
    """Lỗi do file; nội dung được hiện thẳng cho người dùng."""


class ScannedReport(ReportError):
    """File là ảnh quét mà chưa có bộ đọc chữ; n: số trang cần đọc."""

    def __init__(self, n):
        super().__init__("File này gần như không có chữ, có thể là bản quét ảnh. Hãy dùng bản PDF có thể bôi đen chữ.")
        self.n = n


# ---------- chuẩn hoá chữ và số ----------

def normalize(text):
    t = text.lower().replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"').replace("\u00a0", " ")
    t = re.sub(r"[\u2013\u2014]", " - ", t)
    t = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)
    t = re.sub(r"([$€£])\s*", r"\1 ", t)
    t = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1% ( \1 % )", t)
    t = re.sub(r"([(),;:?\"])", r" \1 ", t)
    t = re.sub(r"\.(?=\s*$)", " .", t)
    return re.sub(r"\s+", " ", t).strip()


def normalize_cell(raw):
    """"$ (23,158)" -> "$ -23158 ( 23158 )", "10.3%" -> "10.3% ( 10.3 % )", "—" -> "-"."""
    m = re.search(NUM, raw)
    if not m:
        return "-"
    n = m[0].replace(",", "")
    neg = bool(re.search(r"\(|^[$€£]?\s*[-–—]", raw))
    cur = re.search(r"[$€£]", raw)
    if "%" in raw:
        return f"-{n}% ( {n} % )" if neg else f"{n}% ( {n} % )"
    return (f"{cur[0]} " if cur else "") + (f"-{n} ( {n} )" if neg else n)


# ---------- dựng lại dòng và ô từ vị trí chữ ----------

def _segments(page):
    """Các mẩu chữ [x0, y0, x1, y1, chữ], y tính từ mép trên xuống. Đọc từng ký tự theo thứ tự trong file:
    dấu cách lấy từ chính PDF, còn khoảng trống lớn (hoặc khoảng trống giữa hai con số) là ranh giới hai ô."""
    tp, H, out, cur = page.get_textpage(), page.get_height(), [], None
    space = False
    for i in range(tp.count_chars()):
        ch = chr(pdfium_c.FPDFText_GetUnicode(tp.raw, i))
        if ch in "\r\n":
            cur, space = None, False
            continue
        if ch.isspace() or ch in "\u200b\ufeff":
            space = True
            continue
        if ord(ch) < 32 or ch in "\ufffe\uffff\u0002":             # gạch nối cuối dòng do pdfium đánh dấu
            ch = "-"
        l, b, r, t = tp.get_charbox(i, loose=True)
        h = max(t - b, 1.0)
        if cur is not None:
            gap = l - cur[2]
            same = abs((t + b) / 2 - cur[5]) < 0.35 * max(h, cur[6])
            numbers = space and re.search(r"[\d)%—–-]$", cur[4]) and (ch.isdigit() or ch in "$€£(—–")
            if not same or gap > 0.9 * h or gap < -2 * h or (numbers and gap > 0.38 * h):
                cur = None
        if cur is None:
            cur = [l, H - t, r, H - b, ch, (t + b) / 2, h]
            out.append(cur)
        else:
            cur[4] += (" " if space else "") + ch
            cur[0], cur[1], cur[2], cur[3] = min(cur[0], l), min(cur[1], H - t), max(cur[2], r), max(cur[3], H - b)
        space = False
    return [s[:5] for s in out]


VN_MONEY = re.compile(r"\(?-?\d{1,3}(?:\.\d{3}){2,}\)?")              # "1.234.567", "(1.234.567)"
NOTE_REF = re.compile(r"[IVX]{1,5}\.\d{1,2}(?:\([a-z]\))?")            # số thuyết minh "V.16"


def _visual_lines(segs):
    """Gom các mẩu cùng độ cao thành dòng, rồi gộp mẩu nằm sát nhau thành ô."""
    lines = []
    for s in sorted(segs, key=lambda s: ((s[1] + s[3]) / 2, s[0])):
        mid, height = (s[1] + s[3]) / 2, s[3] - s[1]
        last = lines[-1] if lines else None
        if last and abs(mid - last["mid"]) < 0.4 * max(height, last["h"]):
            last["segs"].append(s)
            last["h"] = max(last["h"], height)
        else:
            lines.append({"mid": mid, "h": height, "segs": [s]})
    out = []
    for ln in lines:
        cells = []
        for s in sorted(ln["segs"], key=lambda s: s[0]):
            prev = cells[-1] if cells else None
            glue = prev and (s[0] - prev[2] < 0.45 * ln["h"] or re.fullmatch(r"[$€£(]+", prev[4]) or re.fullmatch(r"[)%]+", s[4]))
            # hai con số đứng cạnh nhau là hai ô, dù khoảng cách nhỏ
            if glue and CELL.match(prev[4]) and CELL.match(s[4]) and re.search(r"\d", prev[4]) and re.search(r"\d", s[4]):
                glue = False
            if glue and VN_MONEY.fullmatch(s[4].strip()) and (VN_MONEY.fullmatch(prev[4].strip()) or NOTE_REF.fullmatch(prev[4].strip())):
                glue = False
            if glue:
                prev[2], prev[1], prev[3] = max(prev[2], s[2]), min(prev[1], s[1]), max(prev[3], s[3])
                prev[4] += " " + s[4]
            else:
                cells.append(list(s))
        for c in cells:
            c[4] = re.sub(r"\s+", " ", c[4]).strip()
        out.append({"cells": cells, "y0": min(c[1] for c in cells), "y1": max(c[3] for c in cells), "h": ln["h"]})
    return out


def _is_row(line):
    """Dòng bảng: một tên dòng có chữ (hoặc là một năm, như bảng nợ đến hạn), theo sau chỉ gồm các ô số."""
    c = line["cells"]
    if len(c) >= 2 and YEAR.fullmatch(c[0][4]) and any(YEAR.fullmatch(x[4]) for x in c[1:]):
        return False                                             # hàng tiêu đề "2023 2022 2021"
    return len(c) >= 2 and re.search(r"[A-Za-z]{2}|^(?:19|20)\d\d$", c[0][4]) and all(CELL.match(x[4]) for x in c[1:]) \
        and any(re.search(r"\d", x[4]) for x in c[1:]) and len(c[0][4]) < 160


def _is_section(label):
    """Tiêu đề mục trong bảng, ví dụ "Net sales:" hoặc "Cost of revenues"; không tính câu dẫn vào bảng."""
    s = label.strip()
    return len(s) < 90 and not UNIT.search(s) and (s.endswith(":") or bool(SECTION_HEAD.fullmatch(s)))


def _columns(rows):
    """Gom mép phải của các ô số thành cột: list [trái, phải]."""
    cols = []
    for x0, x1 in sorted(((c[0], c[2]) for r in rows for c in r["cells"][1:]), key=lambda p: p[1]):
        if cols and x1 - cols[-1][1] < 14:
            cols[-1] = [min(cols[-1][0], x0), max(cols[-1][1], x1)]
        else:
            cols.append([x0, x1])
    return cols


def _col_of(cell, cols):
    return min(range(len(cols)), key=lambda i: abs(cols[i][1] - cell[2]))


def _header(above, cols):
    """Tên từng cột, ghép từ các dòng ngay phía trên bảng (dừng khi gặp dòng số). above: từ gần đến xa."""
    names, used = [[] for _ in cols], 0
    left = cols[0][0] - 60
    for ln in above[:6]:
        if _is_row(ln) or sum(bool(CELL.match(c[4])) and not YEAR.fullmatch(c[4]) for c in ln["cells"]) >= len(ln["cells"]) / 2:
            break
        cells = [c for c in ln["cells"] if c[2] > left]
        prose = len(ln["cells"]) == 1 and len(ln["cells"][0][4]) > 60
        has_year = any(YEAR.search(c[4]) for c in cells)
        if not cells or prose or (UNIT.search(" ".join(c[4] for c in ln["cells"])) and not has_year) or (len(cells) == 1 and cells[0][0] < left - 40 and not YEAR.search(cells[0][4])):
            if used:
                break
            continue
        if len(cells) == 1 and len(cols) > 1:                      # tiêu đề chung cho mọi cột, ví dụ "Years ended December 31,"
            has_month = bool(re.search(MONTH, cells[0][4], re.I))
            if GROUP_HEAD.search(cells[0][4]) and not (has_month and any(re.search(MONTH, " ".join(n), re.I) for n in names)):
                for n in names:
                    n.insert(0, cells[0][4])
        elif 1 < len(cells) < len(cols) and all(not YEAR.fullmatch(c[4]) and not CELL.match(c[4]) for c in cells):
            # tiêu đề nhóm nhiều cột đứng cạnh nhau, ví dụ "Three Months Ended" và "Twelve Months Ended"
            def _dist(c, x):
                edge = 0.0 if c[0] <= x <= c[2] else min(abs(x - c[0]), abs(x - c[2]))
                return (edge, abs((c[0] + c[2]) / 2 - x))
            for idx, col in enumerate(cols):
                cmid = (col[0] + col[1]) / 2
                best = min(cells, key=lambda c: _dist(c, cmid))
                if cmid >= cells[0][0] - 45 and _dist(best, cmid)[1] < 130:
                    names[idx].insert(0, best[4])
        else:
            for c in cells:
                mid = (c[0] + c[2]) / 2
                i = min(range(len(cols)), key=lambda i: abs((cols[i][0] + cols[i][1]) / 2 - mid))
                if abs((cols[i][0] + cols[i][1]) / 2 - mid) < 60:
                    names[i].insert(0, c[4])
        used += 1
    names = [" ".join(n) for n in names]
    return [n if re.search(r"[A-Za-z]", n) or YEAR.search(n) else "" for n in names]   # toàn số thì không phải tên cột


def _sentences(text):
    return [s.strip() for s in re.split(r"(?<=[a-z0-9)%\"”][.!?])\s+(?=[A-Z“\"(])", text) if s.strip()]


def _box(cells):
    return [round(min(c[0] for c in cells), 1), round(min(c[1] for c in cells), 1),
            round(max(c[2] for c in cells), 1), round(max(c[3] for c in cells), 1)]


def _parse_page(lines, page_no):
    """Tách một trang thành dòng bảng và câu chữ."""
    out, para, prev = [], [], None
    flags = [_is_row(ln) for ln in lines]
    top_text = " ".join(c[4] for ln in lines[:8] for c in ln["cells"])
    is_stmt = bool(CONSOLIDATED_STMT.search(top_text)) and not bool(NON_PRIMARY_STMT.search(top_text))

    def flush():
        if para:
            raw = re.sub(r"(\w)- (?=[a-z])", r"\1-", " ".join(c[4] for ln in para for c in ln["cells"]))
            for s in _sentences(raw):
                if len(re.findall(r"[A-Za-z]{2,}", s)) >= 3:
                    out.append({"page": page_no, "raw": s, "text": normalize(s), "box": _box([c for ln in para for c in ln["cells"]]),
                                "row": None, "header": None, "stmt": False})
            para.clear()

    i = 0
    while i < len(lines):
        if not flags[i]:
            ln = lines[i]
            if para and (ln["y0"] - para[-1]["y1"] > 1.1 * max(ln["h"], 7) or abs(ln["h"] - para[-1]["h"]) > 4):
                flush()
            para.append(ln)
            i += 1
            continue
        # một bảng: các dòng số liên tiếp, cho phép xen tối đa 3 dòng tiêu đề mục
        j, last = i, i
        while j < len(lines) and j - last <= 3 and lines[j]["y0"] - lines[last]["y1"] < 70:
            if flags[j]:
                last = j
            j += 1
        block = list(range(i, last + 1))
        rows = [lines[k] for k in block if flags[k]]
        cols = _columns(rows)
        above = [lines[k] for k in range(i - 1, max(-1, i - 9), -1)]
        header = _header(above, cols)
        inherit = ""
        if prev and not all(YEAR.search(h) for h in header) and any(YEAR.search(h) for h in prev["header"]):
            # bảng bị ngắt giữa trang: kế thừa tên cột theo mép phải của các cột thẳng hàng
            inherited = False
            for idx, col in enumerate(cols):
                if not YEAR.search(header[idx]):
                    match = min(range(len(prev["cols"])), key=lambda p: abs(prev["cols"][p][1] - col[1]))
                    if abs(prev["cols"][match][1] - col[1]) < 18 and YEAR.search(prev["header"][match]):
                        header[idx] = prev["header"][match]
                        inherited = True
            if inherited:
                inherit = prev["unit"]
        unit = next((m[0] for ln in above for m in [UNIT.search(" ".join(c[4] for c in ln["cells"]))] if m), "") or inherit
        prev = {"cols": cols, "header": header, "unit": unit}
        for ln in list(para):                                       # tiêu đề cột đã dùng thì không còn là câu chữ
            if any(YEAR.search(c[4]) or re.search(MONTH, c[4], re.I) for c in ln["cells"]) and len(" ".join(c[4] for c in ln["cells"])) < 90:
                para.remove(ln)
        flush()
        section, fresh = "", False                                  # fresh: dòng số đầu tiên ngay sau tên mục
        for ln in reversed(above[:3]):                              # mục nằm ngay trên dòng số đầu tiên, ví dụ "Net sales:"
            if len(ln["cells"]) == 1 and _is_section(ln["cells"][0][4]):
                section, fresh = ln["cells"][0][4].rstrip(":").strip(), True
        pending, before = "", ""
        labels = Counter(r["cells"][0][4] for r in rows)
        for k in block:
            ln = lines[k]
            if not flags[k]:
                label = " ".join(c[4] for c in ln["cells"])
                if len(ln["cells"]) == 1 and _is_section(label):
                    section, fresh, pending = label.rstrip(":").strip(), True, ""
                elif len(ln["cells"]) == 1 and len(label) < 160:
                    pending = (pending + " " + label).strip()       # tên dòng dài bị ngắt xuống dòng
                elif sum(bool(YEAR.search(c[4])) for c in ln["cells"]) >= 1:
                    new = _header([ln], cols)
                    header = [n or o for n, o in zip(new, header)]
                continue
            name = ln["cells"][0][4]
            if pending and name[:1].islower():
                name = f"{pending} {name}"
            pending = ""
            cells = [""] * len(cols)
            for c in ln["cells"][1:]:
                cells[_col_of(c, cols)] = c[4]
            total = re.match(r"total|net |gross|cash (?:generated|provided|used)|(?:operating|net) income|income before|earnings before|(?:net )?increase", name, re.I)
            # "Net sales" ngay dưới mục "Americas:" thuộc về mục đó; "Total..." thì không
            inside = section and (not total or fresh or labels[name] > 1) and not re.match("total", name, re.I)
            owner = section if inside else ""
            if labels[name] > 1 and not fresh and labels[before] == 1 and DEPENDENT_SUBROW.search(name) and not re.match(r"total\b", before, re.I):
                owner = before
            full = f"{owner} : {name}" if owner else name
            before = name
            fresh = False
            if total and not inside:
                section = section if re.match(r"net |gross", name, re.I) and not re.match(r"net (?:income|earnings|increase)", name, re.I) else ""
            keep = [n for n, c in enumerate(cells) if c]
            short = re.search(r"in (?:millions|thousands|billions)", unit, re.I)    # đơn vị viết gọn cho model
            head = [f"( {short[0].lower()} )" if short else ""] + [normalize(header[n]) or f"column {n + 1}" for n in keep]
            row = [normalize(full)] + [normalize_cell(cells[n]) for n in keep]
            out.append({"page": page_no, "raw": "  |  ".join([full] + [cells[n] for n in keep]), "text": row_to_text(head, row),
                        "box": _box(ln["cells"]), "row": row, "header": head, "raw_header": [header[n] for n in keep], "unit": unit.strip("() "),
                        "stmt": is_stmt})
        i = last + 1
    flush()
    return out


def parse_pdf(source, max_pages=None, ocr=None, max_scanned=150, progress=None):
    """source: đường dẫn hoặc bytes. Trả về {"n_pages", "lines", "lang", "scanned", "year"},
    scanned là {số trang: các mẩu chữ đã đọc} của những trang ảnh quét. PDFium không chạy song song được: người gọi tự khoá.

    ocr: hàm nhận một trang PDF, trả về các mẩu chữ (Ocr().segments), dùng cho trang không có chữ; bỏ trống thì báo lỗi nếu file là ảnh quét.
    progress: hàm nhận (số trang đã đọc, tổng số trang)."""
    try:
        pdf = pdfium.PdfDocument(source)
    except pdfium.PdfiumError as e:
        raise ReportError("File PDF có mật khẩu, hãy gỡ mật khẩu rồi gửi lại." if "password" in str(e).lower()
                          else "Không mở được file. Hãy kiểm tra đây có phải file PDF không.") from None
    try:
        images = {}
        if max_pages and len(pdf) > max_pages:
            raise ReportError(f"File có {len(pdf)} trang, demo chỉ nhận tối đa {max_pages} trang.")
        segs = [_segments(pdf[i]) for i in range(len(pdf))]
        size = lambda p: sum(len(s[4]) for s in p)
        scanned = []
        if sum(map(size, segs)) < 200 * len(segs):                   # trang văn bản thường có trên 1.000 ký tự
            scanned = [i for i, p in enumerate(segs) if size(p) < 200]
            if len(scanned) > max_scanned:
                raise ReportError(f"File có {len(scanned)} trang dạng ảnh quét, demo chỉ đọc được tối đa {max_scanned} trang như vậy.")
            if ocr is None:
                raise ScannedReport(len(scanned))
            for n, i in enumerate(scanned):
                if progress:
                    progress(n, len(scanned))
                w = pdf[i].get_width()
                segs[i] = [s for s in ocr(pdf[i]) if s[0] < 0.925 * w]       # lề phải thường là con dấu giáp lai
                images[i + 1] = [[*(round(v, 1) for v in s[:4]), s[4]] for s in segs[i]]
        pages = [_visual_lines(p) for p in segs]
    finally:
        pdf.close()
    if not any(pages):
        raise ReportError("Không đọc được chữ nào trong file này.")
    vi = pdf_vi.is_vietnamese(c[4] for p in pages for ln in p for c in ln["cells"])
    # đầu trang và chân trang lặp lại ở nhiều trang thì bỏ
    key = lambda ln: re.sub(r"\d+", "#", pdf_vi.plain(" ".join(c[4] for c in ln["cells"])) if vi else " ".join(c[4] for c in ln["cells"]))
    seen = Counter(k for p in pages for k in {key(ln) for ln in p[:2] + p[-2:]})
    limit = max(3, 0.3 * len(pages))
    pages = [[ln for ln in p if seen[key(ln)] < limit] for p in pages]
    if vi:
        lines, year = pdf_vi.parse_pages(pages, normalize, [i + 1 for i in scanned])
    else:
        lines, year = [x for n, p in enumerate(pages, 1) for x in _parse_page(p, n)], None
    for i, ln in enumerate(lines):
        ln["id"] = i
    return {"n_pages": len(pages), "lines": lines, "lang": "vi" if vi else "en", "scanned": images, "year": year}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--page", type=int)
    ap.add_argument("--ocr", action="store_true", help="đọc cả trang dạng ảnh quét")
    args = ap.parse_args()
    if args.ocr:
        from ocr import Ocr
    rep = parse_pdf(args.pdf, ocr=Ocr().segments if args.ocr else None)
    print(f"{rep['n_pages']} trang, tiếng {'Việt' if rep['lang'] == 'vi' else 'Anh'}, {len(rep['lines'])} dòng, {sum(bool(x['row']) for x in rep['lines'])} dòng bảng")
    for x in rep["lines"]:
        if args.page in (None, x["page"]):
            print(f"[{x['page']}] {'BẢNG' if x['row'] else 'CHỮ '} {x['text']}")
