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
        if sub:
            self.text(x + w / 2, y + h / 2 - 11, title, 17, "white", 600)
            self.text(x + w / 2, y + h / 2 + 12, sub, 14, "white")
        else:
            self.text(x + w / 2, y + h / 2, title, 17, "white", 600)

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


if __name__ == "__main__":
    browser = next((b for b in BROWSERS if Path(b).exists()), None)
    jobs = []
    for make in (tong_quan, du_lieu, huan_luyen, cac_nhanh, ghi_lai):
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
