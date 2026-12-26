"""Những thứ riêng của báo cáo tiếng Việt: cách viết số, tên cột theo năm, tên gọi các chỉ tiêu chuẩn.

Model luôn nhìn thấy số viết kiểu FinQA (1234567.8), nên báo cáo viết "1.234.567,8" phải đổi trước khi đưa vào.
"""
import re
import unicodedata

VN_NUM = r"\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+,\d+|\d+(?:\.\d+)?"
VN_CELL = re.compile(rf"^\(?\s*[-–—]?\s*(?:{VN_NUM})\s*%?\s*\)?\s*%?$|^[-–—]+$")
SKIP_COLUMN = re.compile(r"^(?:mã số|mã|thuyết minh|tm|stt|số thứ tự|note|code)$", re.I)


def vn_number(s):
    """"1.234.567,8" -> "1234567.8"; "12,5" -> "12.5"; "7.1" giữ nguyên vì không phải nhóm ba chữ số."""
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+(?:,\d+)?", s):
        return s.replace(".", "").replace(",", ".")
    return s.replace(",", ".") if re.fullmatch(r"\d+,\d+", s) else s


def vn_numbers(text):
    """Đổi mọi số trong một câu tiếng Việt; ngày tháng như 31/12/2023 giữ nguyên."""
    return re.sub(r"(?<![\d.,/])(?:\d{1,3}(?:\.\d{3})+(?:,\d+)?|\d+,\d+)(?![\d/]|[.,]\d)", lambda m: vn_number(m[0]), text)


def vn_cell(raw):
    """"(127.343.500)" -> "-127343500 ( 127343500 )", "12,5%" -> "12.5% ( 12.5 % )", "-" -> "-". Cùng kiểu với FinQA."""
    m = re.search(VN_NUM, raw)
    if not m:
        return "-"
    if len(re.sub(r"\D", "", m[0])) > 16:                             # dài hơn mọi số tiền có thật: OCR đọc dính nhiều số
        return "-"
    n, neg = vn_number(m[0]), bool(re.search(r"\(|^\s*[-–—]", raw))
    if "%" in raw:
        return f"-{n}% ( {n} % )" if neg else f"{n}% ( {n} % )"
    return f"-{n} ( {n} )" if neg else n


def clean_label(s):
    """Bỏ số thứ tự đầu dòng: "III. Các khoản phải thu" -> "Các khoản phải thu"."""
    s = re.sub(r"\s+", " ", re.sub(r"\(\s*\d+[a-z]?\s*=[^)]*\)|\{[^}]*=[^}]*\}", " ", s)).strip()      # bỏ "(50 = 30 + 40)"
    s = re.sub(r"^(?:[-–•+*]\s*|(?:[IVXLC]{1,5}|[A-ZĐ]|\d{1,2}(?:\.\d{1,2})*|[a-zđ])[.)]\s+|\(?[a-zđ\d]{1,2}\)\s*)+", "", s)
    return s.strip(" :;.-") or s


def year_column(header, year):
    """Tên cột tương đối thành có năm: "Năm nay" -> "năm nay ( năm 2023 )". year: năm của báo cáo, None thì giữ nguyên.
    "01/01/2023" là số cuối năm 2022 nên cũng ghi rõ ra; đơn vị tiền dính vào tên cột thì bỏ."""
    h = re.sub(r"(?:triệu |nghìn |ngàn |tỷ )?(?:vnđ|vnd|đồng(?! ))\s*(?=$|[^\w])", " ", header, flags=re.I)
    h = re.sub(r"\s+", " ", h).strip()
    h = re.sub(r"\b0?1/0?1/((?:19|20)\d\d)\b(?! \()", lambda m: f"1/1/{m[1]} ( cuối năm {int(m[1]) - 1} )", h)
    h = re.sub(r"(?i)\bngày 0?1 tháng 0?1 năm ((?:19|20)\d\d)\b(?! \()", lambda m: f"ngày 1 tháng 1 năm {m[1]} ( cuối năm {int(m[1]) - 1} )", h)
    if year is None or re.search(r"(?:19|20)\d\d", h):
        return h.lower()
    low = h.lower()
    for pattern, text in ((r"(?:số )?(?:dư )?cuối (?:năm|kỳ)|số cuối", f"số cuối năm {year}"),
                          (r"(?:số )?(?:dư )?đầu (?:năm|kỳ)|số đầu", f"số đầu năm {year} ( cuối năm {year - 1} )"),
                          (r"năm nay|kỳ này", f"năm nay ( năm {year} )"), (r"năm trước|kỳ trước", f"năm trước ( năm {year - 1} )")):
        if re.search(pattern, low):
            return re.sub(pattern, text, low, count=1)
    return low


def plain(s):
    """Chữ thường không dấu, để so tên chỉ tiêu dù OCR sai dấu."""
    s = unicodedata.normalize("NFD", s.lower().replace("đ", "d"))
    return re.sub(r"[^a-z0-9 ]+", " ", "".join(c for c in s if not unicodedata.combining(c))).strip()


# Chỉ tiêu chuẩn theo Thông tư 200: (mẫu báo cáo, mã số) -> các cách gọi, cách đầu là tên chuẩn
ITEMS = {
    ("B01", "100"): ["tài sản ngắn hạn", "tổng tài sản ngắn hạn"],
    ("B01", "110"): ["tiền và các khoản tương đương tiền", "tiền và tương đương tiền"],
    ("B01", "120"): ["đầu tư tài chính ngắn hạn", "các khoản đầu tư tài chính ngắn hạn"],
    ("B01", "130"): ["các khoản phải thu ngắn hạn", "phải thu ngắn hạn"],
    ("B01", "131"): ["phải thu ngắn hạn của khách hàng", "phải thu khách hàng", "khoản phải thu từ khách hàng"],
    ("B01", "140"): ["hàng tồn kho", "giá trị hàng tồn kho", "tồn kho"],
    ("B01", "200"): ["tài sản dài hạn", "tổng tài sản dài hạn"],
    ("B01", "220"): ["tài sản cố định", "giá trị tài sản cố định"],
    ("B01", "221"): ["tài sản cố định hữu hình", "TSCĐ hữu hình"],
    ("B01", "227"): ["tài sản cố định vô hình", "TSCĐ vô hình"],
    ("B01", "270"): ["tổng cộng tài sản", "tổng tài sản"],
    ("B01", "300"): ["nợ phải trả", "tổng nợ phải trả", "tổng nợ"],
    ("B01", "310"): ["nợ ngắn hạn", "tổng nợ ngắn hạn"],
    ("B01", "311"): ["phải trả người bán ngắn hạn", "phải trả người bán", "khoản phải trả nhà cung cấp"],
    ("B01", "320"): ["vay và nợ thuê tài chính ngắn hạn", "vay ngắn hạn", "nợ vay ngắn hạn"],
    ("B01", "330"): ["nợ dài hạn", "tổng nợ dài hạn"],
    ("B01", "338"): ["vay và nợ thuê tài chính dài hạn", "vay dài hạn", "nợ vay dài hạn"],
    ("B01", "400"): ["vốn chủ sở hữu", "tổng vốn chủ sở hữu"],
    ("B01", "411"): ["vốn góp của chủ sở hữu", "vốn điều lệ", "vốn cổ phần"],
    ("B01", "421"): ["lợi nhuận sau thuế chưa phân phối", "lợi nhuận chưa phân phối"],
    ("B01", "440"): ["tổng cộng nguồn vốn", "tổng nguồn vốn"],
    ("B02", "01"): ["doanh thu bán hàng và cung cấp dịch vụ", "doanh thu bán hàng", "tổng doanh thu"],
    ("B02", "02"): ["các khoản giảm trừ doanh thu", "giảm trừ doanh thu"],
    ("B02", "10"): ["doanh thu thuần về bán hàng và cung cấp dịch vụ", "doanh thu thuần", "doanh thu thuần bán hàng"],
    ("B02", "11"): ["giá vốn hàng bán và dịch vụ cung cấp", "giá vốn hàng bán", "giá vốn"],
    ("B02", "20"): ["lợi nhuận gộp về bán hàng và cung cấp dịch vụ", "lợi nhuận gộp", "lãi gộp"],
    ("B02", "21"): ["doanh thu hoạt động tài chính", "doanh thu tài chính"],
    ("B02", "22"): ["chi phí tài chính"],
    ("B02", "23"): ["chi phí lãi vay", "lãi vay phải trả trong năm"],
    ("B02", "25"): ["chi phí bán hàng"],
    ("B02", "26"): ["chi phí quản lý doanh nghiệp", "chi phí quản lý"],
    ("B02", "30"): ["lợi nhuận thuần từ hoạt động kinh doanh", "lợi nhuận hoạt động kinh doanh"],
    ("B02", "31"): ["thu nhập khác"],
    ("B02", "32"): ["chi phí khác"],
    ("B02", "50"): ["tổng lợi nhuận kế toán trước thuế", "lợi nhuận trước thuế", "lãi trước thuế"],
    ("B02", "51"): ["chi phí thuế thu nhập doanh nghiệp hiện hành", "thuế TNDN hiện hành", "chi phí thuế TNDN hiện hành"],
    ("B02", "60"): ["lợi nhuận sau thuế thu nhập doanh nghiệp", "lợi nhuận sau thuế", "lãi ròng", "lãi sau thuế", "lợi nhuận ròng"],
    ("B02", "61"): ["lợi nhuận sau thuế của cổ đông công ty mẹ", "lợi nhuận sau thuế thuộc về cổ đông công ty mẹ"],
    ("B02", "70"): ["lãi cơ bản trên cổ phiếu", "EPS", "lãi trên mỗi cổ phiếu"],
    ("B03", "20"): ["lưu chuyển tiền thuần từ hoạt động kinh doanh", "dòng tiền thuần từ hoạt động kinh doanh", "dòng tiền từ hoạt động kinh doanh"],
    ("B03", "30"): ["lưu chuyển tiền thuần từ hoạt động đầu tư", "dòng tiền từ hoạt động đầu tư"],
    ("B03", "40"): ["lưu chuyển tiền thuần từ hoạt động tài chính", "dòng tiền từ hoạt động tài chính"],
    ("B03", "50"): ["lưu chuyển tiền thuần trong năm", "dòng tiền thuần trong năm"],
    ("B03", "70"): ["tiền và tương đương tiền cuối năm"],
}
# Chỉ số quen thuộc: tên gọi -> (tử số, mẫu số)
RATIOS = [
    (["biên lợi nhuận gộp", "tỷ suất lợi nhuận gộp"], ("B02", "20"), ("B02", "10")),
    (["biên lợi nhuận ròng", "tỷ suất lợi nhuận sau thuế trên doanh thu thuần", "biên lãi ròng"], ("B02", "60"), ("B02", "10")),
    (["hệ số thanh toán hiện hành", "tỷ số thanh toán hiện hành"], ("B01", "100"), ("B01", "310")),
    (["hệ số nợ trên vốn chủ sở hữu", "tỷ lệ nợ trên vốn chủ sở hữu"], ("B01", "300"), ("B01", "400")),
    (["hệ số nợ trên tổng tài sản", "tỷ lệ nợ trên tổng tài sản"], ("B01", "300"), ("B01", "270")),
]


# chữ viết tắt hay gặp trong câu hỏi, báo cáo thì luôn viết đầy đủ
SHORT = {"EPS": "lãi cơ bản trên cổ phiếu", "LNST": "lợi nhuận sau thuế", "LNTT": "lợi nhuận trước thuế", "LNG": "lợi nhuận gộp", "DTT": "doanh thu thuần", "VCSH": "vốn chủ sở hữu",
         "TSCĐ": "tài sản cố định", "TSNH": "tài sản ngắn hạn", "TSDH": "tài sản dài hạn", "HTK": "hàng tồn kho", "GVHB": "giá vốn hàng bán", "CPBH": "chi phí bán hàng",
         "QLDN": "quản lý doanh nghiệp", "TNDN": "thu nhập doanh nghiệp", "HĐKD": "hoạt động kinh doanh", "XDCB": "xây dựng cơ bản", "NVL": "nguyên vật liệu"}
_SHORT = re.compile(rf"\b({'|'.join(SHORT)})\b")


def spell_out(question):
    """"LNST năm 2023?" -> "lợi nhuận sau thuế năm 2023?". Chỉ nhận chữ viết hoa để không đụng vào từ thường."""
    return _SHORT.sub(lambda m: SHORT[m[1]], question)
