"""Đọc chữ trên trang PDF dạng ảnh quét (hầu hết báo cáo tài chính Việt Nam đã kiểm toán là loại này).

    python src/ocr.py bao_cao.pdf --page 7      # in các mẩu chữ đọc được ở một trang

Ba model, đều giấy phép Apache 2.0 và chạy tại chỗ:
    1. PP-OCRv6 det          tìm khung của từng mẩu chữ, nên giữ được vị trí để dựng bảng và bôi vàng
    2. PP-OCRv6 rec          đọc các mẩu là số, rất nhanh; bảng chữ của nó thiếu nhiều dấu tiếng Việt
    3. PaddleOCR-VL 1.5      đọc lại các mẩu có chữ, có đủ dấu tiếng Việt
"""
import argparse
import re

import pypdfium2 as pdfium
import torch

DET, REC, TEXT = "PaddlePaddle/PP-OCRv6_medium_det_safetensors", "PaddlePaddle/PP-OCRv6_medium_rec_safetensors", "PaddlePaddle/PaddleOCR-VL-1.5"
WIDTH = 1700                                                         # bề ngang ảnh của một trang, khoảng 200 dpi


def fix_number(s):
    """Số bị sót dấu chấm ngăn hàng nghìn: "97.570693043" -> "97.570.693.043". Chuỗi khác giữ nguyên."""
    s = s.strip()
    m = re.fullmatch(r"(\(?-?)(\d[\d.\s]*)(\)?)", s)
    groups = re.sub(r"\s", "", m[2]).split(".") if m else []
    if len(groups) < 2 or len("".join(groups)) < 7 or min(map(len, groups[1:])) < 3:
        return s
    return m[1] + f"{int(''.join(groups)):,}".replace(",", ".") + m[3]


def split_numbers(seg):
    """Các con số ở nhiều cột (có thể kèm số thuyết minh "V.16") bị khoanh chung một khung: tách ra, chia bề ngang theo số ký tự."""
    x0, y0, x1, y1, s = seg
    num = r"\(?-?\d{1,3}(?:\.\d{3})+\)?"
    note = r"[IVX]{1,5}\.\d{1,2}(?:\([a-z]\))?(?=\s)"
    parts = re.findall(rf"{note}|{num}", s) if re.fullmatch(rf"\s*(?:{note}\s+{num}|{num}\s*{num})\s*(?:{num}\s*)*", s) else []
    if len(parts) < 2:
        return [[x0, y0, x1, y1, fix_number(s)]]
    w, out, at = (x1 - x0) / (sum(map(len, parts)) + 1.5 * (len(parts) - 1)), [], x0
    for p in parts:
        out.append([at, y0, at + w * len(p), y1, p])
        at += w * (len(p) + 1.5)
    return out


class Ocr:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.det = None

    def _load(self):
        from transformers import AutoImageProcessor, AutoModelForImageTextToText, AutoModelForObjectDetection, AutoProcessor
        from transformers.models.pp_ocrv6_small_rec.modeling_pp_ocrv6_small_rec import PPOCRV6SmallRecForTextRecognition
        self.rec_prep, self.rec = AutoImageProcessor.from_pretrained(REC), PPOCRV6SmallRecForTextRecognition.from_pretrained(REC).to(self.device).eval()
        self.vl_prep = AutoProcessor.from_pretrained(TEXT)
        self.vl_prep.tokenizer.padding_side = "left"
        self.vl = AutoModelForImageTextToText.from_pretrained(TEXT, dtype=torch.bfloat16, attn_implementation="sdpa").to(self.device).eval()
        self.det_prep, self.det = AutoImageProcessor.from_pretrained(DET), AutoModelForObjectDetection.from_pretrained(DET).to(self.device).eval()

    def unload(self):
        """Trả lại VRAM khi lâu không dùng."""
        self.det = self.det_prep = self.rec = self.rec_prep = self.vl = self.vl_prep = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def picture(page):
        """(ảnh của trang, tỉ lệ so với toạ độ PDF)."""
        scale = WIDTH / page.get_width()
        return page.render(scale=scale).to_pil().convert("RGB"), scale

    def segments(self, page):
        """Các mẩu chữ [x0, y0, x1, y1, chữ] của một trang PDF, cùng hệ toạ độ với pdf_report._segments."""
        return self.read(*self.picture(page))

    @torch.inference_mode()
    def read(self, im, scale):
        if self.det is None:
            self._load()
        x = self.det_prep(images=im, return_tensors="pt").to(self.device)
        x.pop("original_image_size", None)
        found = self.det_prep.post_process_object_detection(self.det(**x), target_sizes=torch.tensor([[im.height, im.width]]))[0]["boxes"].cpu().numpy()
        boxes = [(b[:, 0].min(), b[:, 1].min(), b[:, 0].max(), b[:, 1].max()) if b.ndim == 2 else tuple(b) for b in found]
        boxes = [tuple(map(float, b)) for b in boxes if b[2] - b[0] > 8 and b[3] - b[1] > 8]
        if not boxes:
            return []
        crops = [im.crop((max(0, a - 3), max(0, b - 2), min(im.width, c + 3), min(im.height, d + 2))) for a, b, c, d in boxes]
        order = sorted(range(len(crops)), key=lambda i: crops[i].width / crops[i].height)      # mẩu dài gần nhau vào một lô
        text = [""] * len(crops)
        for k in range(0, len(order), 32):
            ids = order[k: k + 32]
            out = self.rec(**self.rec_prep(images=[crops[i] for i in ids], return_tensors="pt").to(self.device))
            for i, r in zip(ids, self.rec_prep.post_process_text_recognition(out)):
                text[i] = r["text"] or ""
        words = [i for i in order if len(re.findall(r"[^\W\d_]", text[i])) >= 2]
        for k in range(0, len(words), 24):
            ids = words[k: k + 24]
            for i, s in zip(ids, self._read([crops[i] for i in ids])):
                text[i] = s or text[i]
        return [s for (a, b, c, d), t in zip(boxes, text) if re.search(r"\w|^[-–—]$", t) for s in split_numbers([a / scale, b / scale, c / scale, d / scale, t])]

    def _read(self, crops):
        chat = [[{"role": "user", "content": [{"type": "image", "image": c}, {"type": "text", "text": "OCR:"}]}] for c in crops]
        x = self.vl_prep.apply_chat_template(chat, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt", processor_kwargs={
            "padding": True, "images_kwargs": {"size": {"shortest_edge": 28 * 28 * 16, "longest_edge": 28 * 28 * 200}}}).to(self.device)
        out = self.vl.generate(**x, max_new_tokens=90, do_sample=False)
        out = self.vl_prep.batch_decode(out[:, x["input_ids"].shape[1]:], skip_special_tokens=True)
        return [re.sub(r"\s+", " ", re.sub(r"\\[()\[\]]", " ", s)).strip() for s in out]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--page", type=int, default=1)
    args = ap.parse_args()
    for s in sorted(Ocr().segments(pdfium.PdfDocument(args.pdf)[args.page - 1]), key=lambda s: (round(s[1] / 6), s[0])):
        print([round(v) for v in s[:4]], s[4])
