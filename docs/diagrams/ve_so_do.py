"""Vẽ các sơ đồ của dự án: mỗi sơ đồ ra một file .svg (sửa được) và một file .png.

    python docs/diagrams/ve_so_do.py          # cần Microsoft Edge hoặc Chrome để xuất .png

Phong cách: nền trắng, khối phẳng; XANH DƯƠNG = dữ liệu/bước xử lý, CAM = bước mấu chốt,
XANH LÁ = kết quả được giữ lại, khung XÁM = gom nhóm, nét ĐỨT = vòng lặp hoặc ghi ngược.
"""
import subprocess
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent
BLUE, NAVY, ORANGE, GREEN = "#1F6FB5", "#1B2A57", "#F79A2E", "#4F8F35"
PURPLE, RED, SKY, INK = "#5B4A9E", "#C8322B", "#5AA2F7", "#1A1A1A"
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe"]


class Diagram:
    def __init__(self, name, w, h, title):
        self.name, self.w, self.h, self.p = name, w, h, []
        self.text(w / 2, 36, title, 26, weight=700)

    def add(self, s):
        self.p.append(s)

    def text(self, x, y, lines, size=16, fill=INK, weight=400, anchor="middle", italic=False):
        """y là tâm của cả khối chữ."""
        lines = [lines] if isinstance(lines, str) else lines
        lh = size * 1.3
        y0 = y - lh * (len(lines) - 1) / 2 + size * 0.35
        style = "italic" if italic else "normal"
        for i, s in enumerate(lines):
            self.add(f'<text x="{x}" y="{y0 + i * lh:.1f}" font-size="{size}" fill="{fill}" font-weight="{weight}" '
                     f'font-style="{style}" text-anchor="{anchor}">{escape(s)}</text>')

    def rect(self, x, y, w, h, fill, stroke="none", r=4, sw=1.5, dash=""):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{d}/>')

    def box(self, x, y, w, h, title, sub=None, fill=BLUE):
        self.rect(x, y, w, h, fill)
        c = INK if fill == ORANGE else "white"
        if sub:
            self.text(x + w / 2, y + h / 2 - 11, title, 17, c, 600)
            self.text(x + w / 2, y + h / 2 + 12, sub, 14, c)
        else:
            self.text(x + w / 2, y + h / 2, title, 17, c, 600)

    def panel(self, x, y, w, h, label):
        self.rect(x, y, w, h, "#EFEFEF", "#B8B8B8", r=6)
        self.text(x + 14, y + 20, label, 15, weight=600, anchor="start")

    def circle(self, x, y, r, title, sub):
        self.add(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{ORANGE}" stroke="#D97F14" stroke-width="2"/>')
        n = len(title)
        self.text(x, y - 10 * len(sub), title, 18, weight=700)
        self.text(x, y + 12 * n, sub, 14)

    def arrow(self, pts, color=NAVY, dash=False, sw=2.2, head=True):
        d = "M" + " L".join(f"{x},{y}" for x, y in pts)
        extra = ' stroke-dasharray="8 6"' if dash else ""
        if head:
            extra += f' marker-end="url(#m{color[1:]})"'
        self.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="{sw}"{extra}/>')

    def save(self):
        marks = "".join(f'<marker id="m{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="13" markerHeight="13" '
                        f'markerUnits="userSpaceOnUse" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
                        for c in (NAVY, ORANGE, RED))
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.w}" height="{self.h}" viewBox="0 0 {self.w} {self.h}" '
               f'font-family="Segoe UI, Open Sans, Arial, sans-serif"><defs>{marks}</defs>'
               f'<rect width="100%" height="100%" fill="white"/>\n' + "\n".join(self.p) + "\n</svg>\n")
        path = HERE / f"{self.name}.svg"
        path.write_text(svg, encoding="utf-8")
        return path


def icon(d, kind, x, y, c):
    """Icon nét, tâm (x, y), cỡ khoảng 70px."""
    s = f'fill="none" stroke="{c}" stroke-width="3.5" stroke-linejoin="round" stroke-linecap="round"'
    body = {
        "hoi": f'<path d="M-34,-28 h68 v46 h-38 l-16,16 v-16 h-14 z" {s}/>'
               f'<text y="6" font-size="32" font-weight="700" fill="{c}" text-anchor="middle">?</text>',
        "tim": f'<circle cx="-6" cy="-6" r="24" {s}/><path d="M12,12 L32,32 M-17,-10 h22 M-17,0 h14" {s}/>',
        "db": f'<ellipse cy="-24" rx="30" ry="10" {s}/><path d="M-30,-24 v46 a30,10 0 0 0 60,0 v-46 M-30,-1 a30,10 0 0 0 60,0" {s}/>',
        "xep": f'<path d="M-32,-24 h64 M-32,-8 h48 M-32,8 h32 M-32,24 h16" {s} style="stroke-width:8"/>',
        "van": f'<path d="M-26,-34 h36 l16,16 v52 h-52 z M10,-34 v16 h16 M-14,-6 h28 M-14,6 h28 M-14,18 h18" {s}/>',
        "bang": f'<path d="M-34,-32 h68 v64 h-68 z M-34,-14 h68 M-11,-32 v64 M12,-32 v64 M-34,2 h68 M-34,17 h68" {s}/>',
    }[kind]
    d.add(f'<g transform="translate({x},{y})">{body}</g>')


def mang(d, x, y):
    """Icon mạng nơ-ron màu trắng."""
    cols = [(-34, (-14, 14)), (0, (-22, 0, 22)), (34, (-14, 14))]
    for (x1, a), (x2, b) in zip(cols, cols[1:]):
        for p in a:
            for q in b:
                d.add(f'<line x1="{x + x1}" y1="{y + p}" x2="{x + x2}" y2="{y + q}" stroke="white" stroke-width="1.4"/>')
    for cx, ys in cols:
        for p in ys:
            d.add(f'<circle cx="{x + cx}" cy="{y + p}" r="5" fill="{BLUE}" stroke="white" stroke-width="2"/>')


def tong_quan():
    d = Diagram("01-tong-quan", 1240, 440, "Một câu hỏi đi qua hệ thống như thế nào")
    y = 170
    icon(d, "hoi", 105, y, RED)
    d.text(105, y + 66, "Câu hỏi", 17, weight=700)
    icon(d, "tim", 355, y, PURPLE)
    d.text(355, y + 66, "BM25", 17, weight=700)
    d.text(355, y + 89, "tìm theo từ khóa", 14)
    icon(d, "db", 355, 368, GREEN)
    d.text(405, 368, ["57.600 đoạn trả lời", "(kết quả BM25 đã tính sẵn)"], 14, anchor="start")
    d.arrow([(355, 326), (355, 276)])
    d.rect(545, 78, 220, 196, "#F4F1FB", PURPLE, r=8, sw=2, dash="7 5")
    d.text(655, 102, "FinBERT", 18, weight=700)
    d.text(655, 125, "đọc và chấm từng cặp", 14)
    for i, t in enumerate(("câu hỏi + đoạn 1", "câu hỏi + đoạn 2", "… câu hỏi + đoạn 50")):
        d.rect(565, 143 + i * 42, 180, 32, "#DDD5F2", PURPLE)
        d.text(655, 159 + i * 42, t, 14)
    icon(d, "xep", 905, y, ORANGE)
    d.text(905, y + 66, "Sắp xếp", 17, weight=700)
    d.text(905, y + 89, "điểm cao lên đầu", 14)
    icon(d, "van", 1140, y, GREEN)
    d.text(1140, y + 66, "Top 10", 17, weight=700)
    d.text(1140, y + 89, "đoạn trả lời", 14)
    for x1, x2, t in ((160, 305, ["nhập"]), (405, 538, ["50 ứng viên"]), (772, 855, ["50 điểm"]), (955, 1090, ["giữ 10 đoạn"])):
        d.arrow([(x1, y), (x2, y)])
        d.text((x1 + x2) / 2 - 4, y - 18, t, 14, weight=600)
    return d


def du_lieu():
    d = Diagram("02-luong-du-lieu", 1200, 770, "Dữ liệu đi từ FiQA tới model")
    d.box(290, 70, 620, 50, "FiQA 2018: 6.640 câu hỏi, 57.600 đoạn trả lời")
    d.arrow([(600, 120), (600, 148)], head=False)
    d.arrow([(215, 148), (985, 148)], head=False)
    cols = [
        (215, "Train: 5.676 câu", "Để học", ["Mỗi đáp án đúng ghép với", "4 đoạn sai trong 50 ứng viên"], "73.015 cặp mỗi epoch",
         ["Nhãn 1 nếu đoạn đúng, 0 nếu sai"]),
        (600, "Valid: 631 câu", "Để chọn model", ["Mỗi câu ghép với", "đủ 50 ứng viên BM25"], "31.550 cặp",
         ["64,8% câu có đáp án trong 50 ứng viên"]),
        (985, "Test: 333 câu", "Để báo cáo", ["Mỗi câu ghép với", "đủ 50 ứng viên BM25"], "16.650 cặp",
         ["61,3% câu có đáp án trong 50 ứng viên"]),
    ]
    for x, head, label, b1, b2, note in cols:
        d.arrow([(x, 148), (x, 178)])
        d.box(x - 110, 180, 220, 46, head)
        d.panel(x - 170, 250, 340, 275, label)
        d.arrow([(x, 226), (x, 290)])
        d.rect(x - 150, 292, 300, 70, BLUE)
        d.text(x, 327, b1, 16, "white", 600)
        d.arrow([(x, 362), (x, 398)])
        d.box(x - 150, 400, 300, 50, b2)
        d.text(x, 487, note, 14)
    d.arrow([(600, 525), (600, 556)])
    d.arrow([(215, 525), (215, 645), (508, 645)])
    d.arrow([(985, 525), (985, 645), (692, 645)])
    d.circle(600, 645, 87, ["FinBERT"], ["chấm mức liên quan", "của từng cặp"])
    d.text(360, 628, "học từ cặp đúng và sai", 14, weight=600)
    d.text(840, 628, "chấm một lần, ở cuối", 14, weight=600)
    d.arrow([(541, 709), (20, 709), (20, 327), (62, 327)], ORANGE, dash=True)
    d.text(275, 730, "Sang epoch mới: bốc lại bộ đoạn sai khác", 14)
    return d


def huan_luyen():
    d = Diagram("03-huan-luyen", 1200, 810, "Một lần huấn luyện diễn ra như thế nào")
    d.box(60, 70, 1080, 46, "73.015 cặp (câu hỏi, đoạn trả lời) cho mỗi epoch")
    d.arrow([(310, 116), (310, 156)])
    d.box(200, 158, 220, 44, "1 batch = 16 cặp")
    d.panel(70, 230, 480, 375, "Mỗi batch")
    d.arrow([(310, 202), (310, 263)])
    d.box(110, 265, 400, 60, "Tokenizer", "[CLS] câu hỏi [SEP] đoạn [SEP], tối đa 256 token")
    d.arrow([(310, 325), (310, 350)])
    d.rect(110, 352, 400, 94, BLUE)
    d.text(215, 399, ["FinBERT", "12 lớp"], 17, "white", 600)
    mang(d, 400, 399)
    d.arrow([(310, 446), (310, 470)])
    d.box(110, 472, 400, 44, "1 điểm liên quan cho mỗi cặp")
    d.arrow([(310, 516), (310, 540)])
    d.box(110, 542, 400, 46, "So với nhãn 0/1 (BCE loss)")
    d.arrow([(310, 588), (310, 623)])
    d.circle(310, 707, 82, ["Cập nhật", "trọng số"], ["AdamW, lr 2e-5"])
    d.arrow([(228, 707), (30, 707), (30, 399), (107, 399)], ORANGE, dash=True)
    d.text(126, 728, "Lặp lại 4.564 batch", 14)
    d.panel(700, 230, 440, 375, "Sau mỗi epoch")
    d.arrow([(392, 707), (640, 707), (640, 295), (757, 295)])
    d.text(516, 690, "học hết 1 epoch", 14, weight=600)
    d.box(760, 265, 320, 60, "Chấm 631 câu valid", "xếp hạng 50 ứng viên của từng câu")
    d.arrow([(920, 325), (920, 357)])
    d.box(760, 359, 320, 44, "nDCG@10, MRR@10, P@1")
    d.arrow([(920, 403), (920, 435)])
    d.box(760, 437, 320, 60, "nDCG@10 có cao hơn", "mọi epoch trước đó không?")
    d.arrow([(920, 497), (920, 540)])
    d.text(938, 517, "có", 14, weight=600, anchor="start")
    d.box(760, 542, 320, 46, "Ghi đè vào checkpoint/", fill=GREEN)
    d.arrow([(1080, 467), (1172, 467), (1172, 93), (1143, 93)], ORANGE, dash=True)
    d.text(1160, 175, ["Có hay không cũng học epoch tiếp theo,", "cho đến hết 3 epoch"], 14, anchor="end")
    return d


def cac_nhanh():
    d = Diagram("04-so-sanh-model", 1200, 630, "Ba model, cùng một đề thi")
    y0, blue2 = 310, "#1414F0"
    d.add(f'<path d="M0,{y0} H1200" stroke="{SKY}" stroke-width="20"/>')
    for y, c, name in ((170, "#E8961E", "finbert"), (425, blue2, "bert-base"), (540, "#6FBF4B", "msmarco-minilm")):
        d.add(f'<path d="M225,{y0} C290,{y0} 280,{y} 350,{y} H880" fill="none" stroke="{c}" stroke-width="20"/>')
        d.rect(345, y - 25, 200, 50, "white", c, r=25, sw=4)
        d.text(445, y, name, 17, weight=700)
        for x, t in ((640, "TRAIN"), (760, "VALID"), (880, "TEST")):
            d.add(f'<circle cx="{x}" cy="{y}" r="22" fill="{c}" stroke="white" stroke-width="4"/>')
            d.text(x, y - 38, t, 14, c, 700, italic=True)
    d.rect(18, y0 - 26, 140, 52, "white", "#3E6FB5", r=26, sw=4)
    d.text(88, y0, "BM25 (mốc)", 17, weight=700)
    for x in (225, 880):
        d.add(f'<circle cx="{x}" cy="{y0}" r="24" fill="{SKY}" stroke="white" stroke-width="4"/>')
    icon(d, "bang", 215, 215, INK)
    d.text(215, 155, "50 ỨNG VIÊN MỖI CÂU", 14, "#2F7BD9", 700, italic=True)
    d.text(612, y0 + 30, "Mốc trên test: nDCG@10 0,246 · MRR@10 0,305 · P@1 0,228", 14, "#2F7BD9", 600)
    d.add('<path d="M970,90 h190 a14,14 0 0 1 14,14 v76 a14,14 0 0 1 -14,14 h-190 a14,14 0 0 1 -14,-14 v-76 a14,14 0 0 1 14,-14 z" '
          'fill="#F5C6C9" stroke="#666" stroke-width="1.5"/>')
    d.text(1065, 142, ["Model nào đưa", "đáp án đúng lên", "đầu tốt nhất?"], 18, weight=600)
    red = RED
    d.arrow([(1065, 194), (1065, 540), (908, 540)], red, dash=True)
    d.arrow([(1065, 310), (910, 310)], red, dash=True)
    d.arrow([(1065, 425), (908, 425)], red, dash=True)
    d.arrow([(956, 170), (906, 170)], red, dash=True)
    d.text(600, 602, "Mọi nhánh xếp hạng lại đúng 50 ứng viên của BM25, nên điểm so sánh được với nhau. Kết quả: runs/INDEX.md", 14)
    return d


def ghi_lai():
    d = Diagram("05-ghi-lai-lan-train", 1200, 580, "Mỗi lần train để lại những gì")
    d.box(50, 235, 190, 66, "train.py", "tạo thư mục mới")
    d.panel(360, 75, 490, 405, "runs/<ngày-giờ>_<tên>/")
    rows = [("config.json", "lệnh chạy, siêu tham số, môi trường"), ("input.json", "model gốc, dữ liệu + sha256, ví dụ"),
            ("eval.json", "điểm valid từng epoch, điểm test"), ("output.json", "giữ epoch nào, vì sao, sha256"),
            ("checkpoint/", "trọng số của epoch tốt nhất")]
    d.arrow([(240, 268), (300, 268)], head=False)
    d.arrow([(300, 143), (300, 435)], head=False)
    for i, (n, t) in enumerate(rows):
        y, green = 116 + i * 73, n == "checkpoint/"
        d.rect(390, y, 430, 54, GREEN if green else "white", "none" if green else "#777")
        c = "white" if green else INK
        d.text(406, y + 27, n, 16, c, 700, "start")
        d.text(806, y + 27, t, 14, c, 400, "end")
        d.arrow([(300, y + 27), (387, y + 27)])
    d.box(50, 497, 190, 56, "evaluate.py", "chấm test")
    d.arrow([(240, 525), (895, 525), (895, 289), (823, 289)], ORANGE, dash=True)
    d.text(570, 508, "ghi thêm điểm test vào eval.json", 14)
    d.arrow([(850, 215), (962, 215)])
    d.circle(1050, 240, 90, ["INDEX.md"], ["bảng so sánh", "mọi lần train"])
    return d


def hoi_bao_cao():
    d = Diagram("06-hoi-dap-bao-cao", 1240, 640, "Hỏi đáp trên một file báo cáo tài chính")
    d.box(40, 90, 200, 66, "File PDF", "tiếng Anh hoặc tiếng Việt")
    d.arrow([(240, 123), (297, 123)])
    d.box(300, 90, 330, 66, "Tách câu và dòng bảng", "nhớ số trang, tên cột, mục cha")
    d.arrow([(630, 123), (687, 123)])
    d.box(690, 90, 250, 66, "900 đến 3.900 dòng", "mỗi dòng là một ứng viên")
    d.box(970, 90, 230, 66, "Câu hỏi", "tiếng Anh hoặc tiếng Việt")
    d.panel(40, 215, 560, 330, "Giai đoạn 1: tìm đúng dòng")
    d.arrow([(815, 156), (815, 185), (268, 185), (268, 262)])
    d.arrow([(1085, 156), (1085, 185), (815, 185)], head=False)
    d.box(70, 265, 220, 66, "BM25", "giữ 200 dòng trùng từ khóa")
    d.arrow([(180, 331), (180, 360)])
    d.circle(180, 445, 82, ["Model", "tìm dòng"], ["chấm từng dòng"])
    d.arrow([(290, 298), (440, 298), (440, 407)])
    d.text(365, 281, "thứ hạng BM25", 14, weight=600)
    d.arrow([(262, 445), (327, 445)])
    d.box(330, 410, 240, 70, "Gộp hai thứ hạng", "bỏ dòng lặp ở trang khác")
    d.text(450, 510, "3 dòng đầu đưa vào tính", 14, weight=600)
    d.panel(660, 215, 540, 330, "Giai đoạn 2: tính đáp số")
    d.arrow([(570, 445), (694, 445)])
    d.circle(780, 445, 82, ["Model sinh", "phép tính"], ["chọn số, chọn phép"])
    d.text(780, 298, ["Model không tự viết ra con số,", "chỉ chọn số có trong các dòng", "hoặc hằng số như 100"], 14)
    d.arrow([(862, 445), (917, 445)])
    d.box(920, 410, 250, 70, "Máy thực thi", "(383285 − 394328) ÷ 394328")
    d.arrow([(1045, 410), (1045, 351)])
    d.box(920, 283, 250, 66, "Đáp số: −2,8%", "kèm công thức", fill=GREEN)
    d.arrow([(450, 480), (450, 495)], head=False)
    d.arrow([(450, 525), (450, 592), (497, 592)])
    d.box(500, 566, 300, 52, "Dòng trích dẫn kèm số trang", fill=GREEN)
    d.text(820, 592, "luôn hiện, để người đọc tự kiểm tra lại", 14, anchor="start")
    return d


def train_finqa():
    d = Diagram("07-huan-luyen-finqa", 1200, 560, "Hai model của phần báo cáo được train thế nào")
    d.box(290, 70, 620, 50, "FinQA: 8.281 câu hỏi trên trang báo cáo thật")
    d.arrow([(600, 120), (600, 146), (290, 146), (290, 176)])
    d.arrow([(600, 146), (910, 146), (910, 176)])
    d.panel(40, 178, 500, 300, "Model tìm dòng (src/train.py)")
    d.box(70, 215, 440, 60, "Câu hỏi + 1 dòng của trang", "53.441 cặp mỗi epoch, 1 dòng đúng ghép 4 dòng sai")
    d.arrow([(290, 275), (290, 302)])
    d.box(70, 304, 440, 60, "FinBERT, BERT-base hoặc MiniLM", "học trả lời: dòng này có cần cho câu hỏi không?", fill=ORANGE)
    d.arrow([(290, 364), (290, 391)])
    d.box(70, 393, 440, 60, "Giữ epoch có Recall@3 cao nhất", "trên 883 câu valid", fill=GREEN)
    d.panel(660, 178, 500, 300, "Model sinh phép tính (src/train_gen.py)")
    d.box(690, 215, 440, 60, "Câu hỏi + các dòng tìm được", "thêm 15% câu tra một con số, tự sinh từ bảng")
    d.arrow([(910, 275), (910, 302)])
    d.box(690, 304, 440, 60, "Encoder + decoder LSTM", "học viết: subtract(a, b), divide(#0, b)", fill=ORANGE)
    d.arrow([(910, 364), (910, 391)])
    d.box(690, 393, 440, 60, "Giữ epoch có nhiều đáp số đúng nhất", "trên 883 câu valid", fill=GREEN)
    d.arrow([(510, 423), (600, 423), (600, 245), (687, 245)], ORANGE, dash=True)
    d.text(600, 512, "Nét đứt: model tìm dòng phải train xong trước, vì kết quả của nó là đầu vào của model sinh phép tính.", 14)
    d.text(600, 536, "Test (1.147 câu) để riêng, chỉ chấm một lần ở cuối.", 14)
    return d


def tieng_viet():
    d = Diagram("08-tieng-viet", 1240, 720, "Phần tiếng Việt: dữ liệu để train và lúc trả lời")
    d.panel(40, 70, 1160, 300, "Khi train")
    d.box(70, 110, 330, 60, "FinQA tiếng Anh", "7.134 câu train và valid")
    d.arrow([(400, 140), (447, 140)])
    d.box(450, 110, 330, 60, "Dịch bằng MADLAD-400", "con số giữ nguyên, sai thì dịch lại", fill=ORANGE)
    d.arrow([(780, 140), (827, 140)])
    d.box(830, 110, 340, 60, "Bốn bản của mỗi câu", "Anh, Việt, và hai bản hỏi chéo")
    d.box(70, 200, 330, 60, "Báo cáo của 100 công ty Việt Nam", "chia train, valid, test theo công ty")
    d.arrow([(400, 230), (447, 230)])
    d.box(450, 200, 330, 60, "Tự sinh câu hỏi từ bảng", "biết chắc dòng đúng và đáp số", fill=ORANGE)
    d.arrow([(780, 230), (827, 230)])
    d.box(830, 200, 340, 60, "8.000 câu trên báo cáo Việt thật", "tra số, tăng giảm, tỷ trọng, hệ số")
    d.arrow([(1000, 170), (1000, 197)], head=False)
    d.arrow([(1000, 260), (1000, 287)])
    d.box(450, 290, 720, 56, "Một model tìm dòng (BGE-M3) và một model tính (XLM-RoBERTa) cho cả hai thứ tiếng", fill=GREEN)
    d.panel(40, 400, 1160, 280, "Khi trả lời")
    d.box(70, 440, 250, 60, "Báo cáo tiếng Việt", "thường là ảnh quét")
    d.arrow([(320, 470), (367, 470)])
    d.box(370, 440, 330, 60, "Đọc chữ ngay trên máy chủ", "PP-OCRv6 đọc số, PaddleOCR-VL đọc chữ", fill=ORANGE)
    d.arrow([(700, 470), (747, 470)])
    d.box(750, 440, 420, 60, "Dựng bảng theo mẫu Việt Nam", "bỏ cột mã số; “Số đầu năm” thành ngày cụ thể")
    d.arrow([(960, 500), (960, 607)])
    d.box(70, 530, 250, 60, "Hỏi Việt, báo cáo Anh", "không có từ khóa chung")
    d.arrow([(320, 560), (367, 560)])
    d.box(370, 530, 330, 60, "Dịch câu hỏi sang tiếng Anh", "model dịch nhỏ, train theo từ tài chính", fill=ORANGE)
    d.arrow([(535, 590), (535, 635), (747, 635)])
    d.box(750, 610, 420, 50, "Tìm dòng rồi tính như sơ đồ 6", fill=GREEN)
    return d


if __name__ == "__main__":
    browser = next((b for b in BROWSERS if Path(b).exists()), None)
    jobs = []
    for make in (tong_quan, du_lieu, huan_luyen, cac_nhanh, ghi_lai, hoi_bao_cao, train_finqa, tieng_viet):
        d = make()
        svg = d.save()
        print("đã vẽ", svg.name)
        if browser:
            import tempfile
            jobs.append(subprocess.Popen(
                [browser, "--headless", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                 f"--user-data-dir={tempfile.mkdtemp()}", f"--window-size={d.w},{d.h}",
                 f"--screenshot={svg.with_suffix('.png')}", svg.as_uri()],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
    for j in jobs:
        j.wait(60)
    print("đã xuất .png" if browser else "không thấy Edge/Chrome: chỉ có .svg")
