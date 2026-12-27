"""Kiểm thử tự động cho tách bảng PDF, đồng nghĩa tiếng Anh, phân rã tỷ số tài chính và hậu kiểm đáp số."""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from demo import Engine
from finqa import row_to_text
from pdf_report import _header, _is_section, _parse_page, normalize, normalize_cell, parse_pdf
from report_qa import Report, compute, decompose_question, find_lines, in_words_of, missing_years, numbers_in

FIN_REPORT_DIR = ROOT.parent / "fin_report"
HAS_REAL_REPORTS = all(
    (FIN_REPORT_DIR / name).exists()
    for name in ("meta-q4-fy2024-earnings.pdf", "tesla-10k-2024.pdf", "nvidia-10k-2024.pdf", "berkshire-2024.pdf")
)


class _DummyCollator:
    """Bộ gom lô giả cho unit test hàm compute()."""

    def __call__(self, batch):
        return {"enc": {}, "span": torch.zeros(1, 1, 2, dtype=torch.long), "kind": torch.zeros(1, 1, dtype=torch.long), "opts": [[]]}


class _DummyGenerator:
    """Bộ sinh chương trình giả trả về danh sách beam định sẵn để kiểm thử lớp hậu kiểm."""

    def __init__(self, beams):
        self._beams = beams

    def generate(self, enc, span, kind, opts, beam=6):
        return [self._beams[:beam]]


def _make_row_line(idx, label, headers, values, unit="In millions", stmt=True, page=1):
    head = [f"( {unit.lower()} )" if "in " in unit.lower() else ""] + [normalize(h) for h in headers]
    row = [normalize(label)] + [normalize_cell(v) for v in values]
    return {
        "id": idx,
        "page": page,
        "raw": "  |  ".join([label] + list(values)),
        "text": row_to_text(head, row),
        "box": [0, 0, 100, 10],
        "row": row,
        "header": head,
        "raw_header": list(headers),
        "unit": unit,
        "stmt": stmt,
    }


# ---------- 1. Unit test cho src/pdf_report.py ----------

def test_header_multi_column_group_headers():
    """Tiêu đề nhóm cột đứng cạnh nhau (3M vs 12M) phải gán đủ cho cả hai cột năm phía dưới."""
    cols = [[250, 300], [320, 370], [410, 460], [480, 530]]
    above = [
        {"cells": [[260, 40, 295, 50, "2024"], [330, 40, 365, 50, "2023"], [420, 40, 455, 50, "2024"], [490, 40, 525, 50, "2023"]]},
        {"cells": [[255, 25, 368, 35, "Three Months Ended December 31,"], [415, 25, 528, 35, "Twelve Months Ended December 31,"]]},
    ]
    h = _header(above, cols)
    assert h == [
        "Three Months Ended December 31, 2024",
        "Three Months Ended December 31, 2023",
        "Twelve Months Ended December 31, 2024",
        "Twelve Months Ended December 31, 2023",
    ]


def test_section_without_colon_and_no_total_false_parent():
    """Tiêu đề mục GAAP không có dấu ':' phải tách riêng, không để dòng Total phía trên thành mục cha của Cost of revenues."""
    assert _is_section("Cost of revenues")
    assert _is_section("Revenues")
    assert _is_section("Operating expenses")
    assert not _is_section("Total revenues")

    def ln(y, cells):
        return {"cells": cells, "y0": y, "y1": y + 10, "h": 10}

    lines = [
        ln(10, [[40, 10, 260, 20, "Consolidated Statements of Operations"]]),
        ln(22, [[40, 22, 180, 32, "(in millions)"]]),
        ln(36, [[260, 36, 300, 46, "2024"], [340, 36, 380, 46, "2023"]]),
        ln(50, [[40, 50, 120, 60, "Revenues"]]),
        ln(64, [[40, 64, 150, 74, "Automotive sales"], [260, 64, 300, 74, "$ 72,480"], [340, 64, 380, 74, "$ 78,509"]]),
        ln(78, [[40, 78, 150, 88, "Total revenues"], [260, 78, 300, 88, "97,690"], [340, 78, 380, 88, "96,773"]]),
        ln(92, [[40, 92, 150, 102, "Cost of revenues"]]),
        ln(106, [[40, 106, 150, 116, "Automotive sales"], [260, 106, 300, 116, "61,870"], [340, 106, 380, 116, "65,121"]]),
    ]
    parsed = _parse_page(lines, 52)
    rows = [x for x in parsed if x["row"]]
    assert len(rows) == 3
    assert all(x["stmt"] is True for x in rows)
    assert rows[0]["row"][0] == "revenues : automotive sales"
    assert rows[1]["row"][0] == "total revenues"
    assert rows[2]["row"][0] == "cost of revenues : automotive sales"


def test_header_inheritance_across_split_blocks():
    """Khối bảng tách xuống dưới cùng trang (khác số cột so với khối trên) vẫn kế thừa được tên năm của các cột thẳng hàng."""
    def ln(y, cells):
        return {"cells": cells, "y0": y, "y1": y + 10, "h": 10}

    lines = [
        ln(10, [[40, 10, 180, 20, "(Dollars in millions)"]]),
        ln(24, [[260, 24, 300, 34, "2024"], [340, 24, 380, 34, "2023"], [420, 24, 460, 34, "$ Change"]]),
        ln(40, [[40, 40, 150, 50, "Total revenues"], [260, 40, 300, 50, "$ 97,690"], [340, 40, 380, 50, "$ 96,773"], [420, 40, 460, 50, "$ 917"]]),
        # Khoảng hở dọc > 70pt tạo khối bảng thứ hai chỉ có 2 cột năm
        ln(150, [[40, 150, 150, 160, "Total gross profit"], [260, 150, 300, 160, "$ 17,450"], [340, 150, 380, 160, "$ 17,660"]]),
    ]
    parsed = _parse_page(lines, 41)
    gp = next(x for x in parsed if x["row"] and "gross profit" in x["row"][0])
    assert gp["raw_header"] == ["2024", "2023"]
    assert "millions" in gp["unit"].lower()


# ---------- 2. Unit test cho src/report_qa.py & src/demo.py ----------

def test_in_words_of_english_synonyms():
    """Ánh xạ đồng nghĩa tiếng Anh phải đổi 'total net sales' sang 'revenue' trên báo cáo kiểu NVIDIA mà không phá 'gross profit margin'."""
    fake_report = SimpleNamespace(lines=[
        _make_row_line(0, "Revenue", ["Jan 28, 2024", "Jan 29, 2023"], ["$ 60,922", "$ 26,974"]),
        _make_row_line(1, "Gross profit", ["Jan 28, 2024", "Jan 29, 2023"], ["44,301", "15,356"]),
    ])
    swapped = in_words_of(fake_report, "What were total net sales in fiscal 2024?")
    assert "revenue" in swapped.lower() and "net sales" not in swapped.lower()
    preserved = in_words_of(fake_report, "What was the gross profit margin in 2024?")
    assert "gross profit margin" in preserved.lower()


def test_decompose_question_ratios():
    """Phân rã tỷ số tài chính ẩn phải sinh đủ 2 truy vấn con (tử số + mẫu số) kèm thời kỳ."""
    fake_report = SimpleNamespace(lines=[
        _make_row_line(0, "Total revenues", ["2024"], ["97,690"]),
        _make_row_line(1, "Gross profit", ["2024"], ["17,450"]),
        _make_row_line(2, "Income tax expense (benefit)", ["2024"], ["4,058"]),
        _make_row_line(3, "Income before income tax", ["2024"], ["33,818"]),
    ])
    cr = decompose_question(fake_report, "What was the current ratio as of December 31, 2024?")
    assert len(cr) == 2 and "total current assets" in cr[0].lower() and "total current liabilities" in cr[1].lower() and "2024" in cr[0]

    gm = decompose_question(fake_report, "What was the gross profit margin in 2024?")
    assert len(gm) == 2 and "gross profit" in gm[0].lower() and "total revenues" in gm[1].lower()

    etr = decompose_question(fake_report, "What was the effective tax rate for the year ended January 28, 2024?")
    assert len(etr) == 2 and "income tax" in etr[0].lower() and "before income tax" in etr[1].lower()

    fcf = decompose_question(fake_report, "What was free cash flow in 2024?")
    assert len(fcf) == 2 and "operating activities" in fcf[0].lower() and "property" in fcf[1].lower()


def test_compute_year_grounding_abstains():
    """Khi năm hỏi (2019) không hề tồn tại trong chứng cứ (2024, 2023), compute() phải từ chối trả về None."""
    lines = [_make_row_line(0, "Revenue", ["2024", "2023"], ["$ 164,501", "$ 134,902"])]
    assert missing_years("What was Meta's total revenue in 2019?", lines) == {"2019"}
    gen = (_DummyGenerator([(0.0, [("add", "40111", "164501")])]), _DummyCollator())
    assert compute("What was Meta's total revenue in 2019?", lines, gen, torch.device("cpu")) is None


def test_compute_guardrails_lookup_self_div_same_row_and_outflow():
    """Kiểm thử 4 lớp hậu kiểm: lọc tự bình phương / chia % trên câu tra cứu, lọc tự chia, ưu tiên cùng dòng YoY, sửa dấu dòng tiền âm."""
    dev = torch.device("cpu")

    # 1) Câu tra cứu đơn: bỏ beam tự bình phương (61870*61870) và chọn beam value(97690)
    tesla_lines = [
        _make_row_line(0, "Total revenues", ["2024", "2023"], ["$ 97,690", "$ 96,773"]),
        _make_row_line(1, "Cost of revenues : Automotive sales", ["2024", "2023"], ["61,870", "65,121"]),
    ]
    gen_t1 = (_DummyGenerator([(-0.1, [("multiply", "61870", "61870")]), (-0.3, [("value", "97690", "none")])]), _DummyCollator())
    r_t1 = compute("What were total revenues in 2024?", tesla_lines, gen_t1, dev)
    assert r_t1 is not None and r_t1["answer"] == 97690.0

    # 2) Câu tra cứu đơn khi mọi beam đều sinh phép chia % -> dự phòng trích ô khớp năm từ dòng đầu
    nvda_lines = [_make_row_line(0, "Research and development", ["Jan 28, 2024", "Jan 29, 2023", "% Change"], ["$ 8,675", "$ 7,339", "18%"])]
    gen_n2 = (_DummyGenerator([(-0.05, [("divide", "8675", "18%")])]), _DummyCollator())
    r_n2 = compute("What was research and development expense in fiscal 2024?", nvda_lines, gen_n2, dev)
    assert r_n2 is not None and r_n2["answer"] == 8675.0

    # 3) Tỷ số: bỏ beam tự chia (17450 / 17450 = 100%) và lấy beam hợp lệ (17450 / 97690)
    gm_lines = [
        _make_row_line(0, "Gross profit", ["2024"], ["17,450"]),
        _make_row_line(1, "Total revenues", ["2024"], ["97,690"]),
    ]
    gen_t5 = (_DummyGenerator([(-0.1, [("divide", "17450", "17450")]), (-0.4, [("divide", "17450", "97690")])]), _DummyCollator())
    r_t5 = compute("What was the gross profit margin in 2024?", gm_lines, gen_t5, dev)
    assert r_t5 is not None and abs(r_t5["answer"] - 17450 / 97690) < 1e-4

    # 4) Tăng trưởng 1 chỉ tiêu: ưu tiên beam cùng 1 dòng bảng hợp nhất thay vì trộn 2 dòng
    brk_lines = [
        _make_row_line(0, "Total revenue", ["2024", "2023"], ["26,348", "26,008"], stmt=False, page=65),
        _make_row_line(1, "Total revenues", ["2024", "2023"], ["371,433", "364,482"], stmt=True, page=90),
    ]
    gen_b4 = (_DummyGenerator([
        (-0.1, [("subtract", "371433", "26008"), ("divide", "#0", "364482")]),
        (-0.3, [("subtract", "371433", "364482"), ("divide", "#0", "364482")]),
    ]), _DummyCollator())
    r_b4 = compute("What was the percentage change in total revenues from 2023 to 2024?", brk_lines, gen_b4, dev)
    assert r_b4 is not None and abs(r_b4["answer"] - (371433 - 364482) / 364482) < 1e-4

    # 5) Dòng tiền đầu ra đóng ngoặc âm: free cash flow không bị lỗi trừ số âm thành cộng, còn biến động YoY lỗ->lãi giữ nguyên dấu âm
    cf_lines = [
        _make_row_line(0, "Net cash flows from operating activities", ["2024"], ["30,592"]),
        _make_row_line(1, "Purchases of property, plant and equipment", ["2024"], ["(18,976)"]),
    ]
    gen_b6 = (_DummyGenerator([(-0.1, [("subtract", "30592", "-18976")])]), _DummyCollator())
    r_b6 = compute("What was free cash flow (net cash flows from operating activities minus purchases of property, plant and equipment) in 2024?", cf_lines, gen_b6, dev)
    assert r_b6 is not None and r_b6["answer"] == 11616.0

    yoy_loss_lines = [_make_row_line(0, "Net earnings (loss)", ["2023", "2022"], ["97,147", "(21,998)"])]
    gen_loss = (_DummyGenerator([(-0.1, [("subtract", "97147", "-21998")])]), _DummyCollator())
    r_loss = compute("What was the change in net earnings from 2022 to 2023?", yoy_loss_lines, gen_loss, dev)
    assert r_loss is not None and r_loss["answer"] == 119145.0


def test_demo_english_unit_and_eps_suppression():
    """Đơn vị tiền tệ hiển thị cho báo cáo tiếng Anh nhưng tự ẩn với câu EPS / per share và tỷ lệ phần trăm."""
    rep = SimpleNamespace(lang="en", lines=[
        _make_row_line(0, "Total assets", ["2024"], ["$ 276,054"], unit="In millions, except per share amounts"),
        _make_row_line(1, "Diluted EPS", ["2024"], ["$ 23.86"], unit="In millions, except per share amounts"),
    ])
    res_assets = {"answer": 276054.0, "program": [("value", "276054", "none")], "used": [0]}
    assert Engine._unit(rep, res_assets, "What were total assets as of December 31, 2024?") == "in millions"

    res_eps = {"answer": 23.86, "program": [("value", "23.86", "none")], "used": [1]}
    assert Engine._unit(rep, res_eps, "What was diluted earnings per share in 2024?") is None

    res_pct = {"answer": 0.2022, "program": [("divide", "46431", "229623")], "used": [0]}
    assert Engine._unit(rep, res_pct, "What was the percentage change in total assets?") is None


# ---------- 3. Integration test trên 4 báo cáo PDF thật (bỏ qua nếu không có thư mục fin_report) ----------

@pytest.mark.skipif(not HAS_REAL_REPORTS, reason="Không có sẵn 4 tệp PDF kiểm thử ngoài tại ../fin_report")
def test_real_meta_column_headers():
    """Trên Meta Q4/FY2024 tr.5, dòng Research and development phải tách rõ tiêu đề Three Months vs Twelve Months."""
    rep = parse_pdf(FIN_REPORT_DIR / "meta-q4-fy2024-earnings.pdf")
    rd_rows = [x for x in rep["lines"] if x["page"] == 5 and x["row"] and "research and development" in x["row"][0]]
    assert len(rd_rows) == 1
    rd = rd_rows[0]
    assert rd["stmt"] is True
    assert any("three months" in h and "2024" in h for h in rd["header"][1:])
    assert any("twelve months" in h and "2024" in h for h in rd["header"][1:])
    assert any("twelve months" in h and "2023" in h for h in rd["header"][1:])


@pytest.mark.skipif(not HAS_REAL_REPORTS, reason="Không có sẵn 4 tệp PDF kiểm thử ngoài tại ../fin_report")
def test_real_tesla_section_and_split_headers():
    """Trên Tesla 10-K 2024 tr.52 không còn lỗi gán nhầm 'total revenues : automotive sales' và tr.41 giữ đủ tiêu đề năm."""
    rep = parse_pdf(FIN_REPORT_DIR / "tesla-10k-2024.pdf")
    p52_rows = [x for x in rep["lines"] if x["page"] == 52 and x["row"]]
    assert not any("total revenues : automotive sales" in x["row"][0] for x in p52_rows)
    cost_auto = [x for x in p52_rows if "61870" in x["text"]]
    assert cost_auto and "cost of revenues" in cost_auto[0]["row"][0]
    energy_rev = [x for x in p52_rows if "10086" in x["text"]]
    assert energy_rev and "total automotive revenues" not in energy_rev[0]["row"][0]

    p41_gp = [x for x in rep["lines"] if x["page"] == 41 and x["row"] and "total gross profit" in x["row"][0]]
    assert p41_gp and all(y in " ".join(p41_gp[0]["raw_header"]) for y in ("2024", "2023", "2022"))


@pytest.mark.skipif(not HAS_REAL_REPORTS, reason="Không có sẵn 4 tệp PDF kiểm thử ngoài tại ../fin_report")
def test_real_4_reports_retrieval_hit_at_5():
    """Kiểm thử truy hồi trên 22 câu tiếng Anh ở 4 báo cáo thật: Hit@5 >= 21/22 và xử lý đúng tỷ số ẩn, đồng nghĩa, BCTC hợp nhất."""
    cases = [
        ("meta-q4-fy2024-earnings.pdf", "M1", "What were total assets as of December 31, 2024?", {276054}),
        ("meta-q4-fy2024-earnings.pdf", "M2", "What was Meta's revenue for the twelve months ended December 31, 2024?", {164501}),
        ("meta-q4-fy2024-earnings.pdf", "M3", "What was the change in research and development expenses for the twelve months ended December 31 from 2023 to 2024?", {43873, 38483}),
        ("meta-q4-fy2024-earnings.pdf", "M4", "What was the percentage change in total assets from December 31, 2023 to December 31, 2024?", {276054, 229623}),
        ("meta-q4-fy2024-earnings.pdf", "M5", "What was the current ratio as of December 31, 2024?", {100045, 33596}),
        ("tesla-10k-2024.pdf", "T1", "What were total revenues in 2024?", {97690}),
        ("tesla-10k-2024.pdf", "T2", "What were energy generation and storage revenues in 2024?", {10086}),
        ("tesla-10k-2024.pdf", "T3", "What was the average of total revenues for 2022, 2023 and 2024?", {97690, 96773, 81462}),
        ("tesla-10k-2024.pdf", "T4", "What was the percentage change in research and development expenses from 2023 to 2024?", {4540, 3969}),
        ("tesla-10k-2024.pdf", "T5", "What was the gross profit margin in 2024?", {17450, 97690}),
        ("nvidia-10k-2024.pdf", "N1", "What was net income for the year ended January 28, 2024?", {29760}),
        ("nvidia-10k-2024.pdf", "N2", "What was research and development expense in fiscal 2024?", {8675}),
        ("nvidia-10k-2024.pdf", "N3", "What was the increase in operating income from the year ended January 29, 2023 to the year ended January 28, 2024?", {32972, 4224}),
        ("nvidia-10k-2024.pdf", "N4", "What was the percentage change in revenue from the year ended January 29, 2023 to the year ended January 28, 2024?", {60922, 26974}),
        ("nvidia-10k-2024.pdf", "N5", "What was the effective tax rate for the year ended January 28, 2024?", {4058, 33818}),
        ("nvidia-10k-2024.pdf", "N6", "What were total net sales in fiscal 2024?", {60922}),
        ("berkshire-2024.pdf", "B1", "What were total revenues in 2024?", {371433}),
        ("berkshire-2024.pdf", "B2", "What were insurance premiums earned in 2024?", {88257}),
        ("berkshire-2024.pdf", "B3", "What was the change in total assets from 2023 to 2024?", {1153881, 1069978}),
        ("berkshire-2024.pdf", "B4", "What was the percentage change in total revenues from 2023 to 2024?", {371433, 364482}),
        ("berkshire-2024.pdf", "B5", "What percentage of total assets were total liabilities as of December 31, 2024?", {502226, 1153881}),
        ("berkshire-2024.pdf", "B6", "What was free cash flow (net cash flows from operating activities minus purchases of property, plant and equipment and equipment held for lease) in 2024?", {30592, 18976}),
    ]
    loaded = {}
    hits = {}
    top1_stmt_ok = {}
    for fname, qid, q, need in cases:
        if fname not in loaded:
            loaded[fname] = Report(FIN_REPORT_DIR / fname, fname)
        found = [x for x, _, _ in find_lines(loaded[fname], q, None, torch.device("cpu"))]
        hits[qid] = need <= numbers_in(found[:5])
        if qid in ("B1", "N6"):
            top1_stmt_ok[qid] = need <= numbers_in(found[:1])
    total_hits = sum(hits.values())
    missed = [qid for qid, ok in hits.items() if not ok]
    assert total_hits >= 21, f"Hit@5 chỉ đạt {total_hits}/22, trượt: {missed}"
    for key_q in ("M5", "T5", "N5", "N6", "B1", "B6"):
        assert hits[key_q], f"Câu trọng tâm {key_q} chưa đủ số cần thiết trong top-5"
    assert top1_stmt_ok["B1"], "Total revenues hợp nhất (371,433) phải xếp hạng #1 thay vì bảng mảng con BHE (26,348)"
    assert top1_stmt_ok["N6"], "Câu hỏi 'total net sales' trên báo cáo dùng nhãn 'revenue' phải đưa 60,922 lên hạng #1"
