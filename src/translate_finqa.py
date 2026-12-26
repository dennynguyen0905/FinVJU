"""Dịch FinQA sang tiếng Việt bằng MADLAD-400 3B (Apache-2.0), giữ đúng từng con số. Cần GPU khoảng 8 GB.

    python src/translate_finqa.py [--limit 40]     # ghi data/finqa_vi/{train,dev,test}.json

Bản dịch của mỗi câu được lưu dần vào data/finqa_vi/cache.jsonl nên bị ngắt thì chạy lại là làm tiếp.
Câu nào dịch xong mà thiếu số thì dịch lại bằng beam search; vẫn thiếu thì giữ câu tiếng Anh.
"""
import argparse
import json
import re
import time
from collections import Counter

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from data import DATA
from finqa import FILES, load_finqa
from pdf_report import normalize
from program import TABLE_OPS, parse, to_text
from vietnam import vn_number

MODEL = "google/madlad400-3b-mt"
OUT = DATA / "finqa_vi"
NUM = r"\d*\.\d+|\d+"


def clean(s):
    """Bỏ các dấu vết riêng của FinQA để model dịch đọc như câu bình thường."""
    s = re.sub(r"\b2019s\b", "'s", s)                                     # ’s bị hỏng mã
    s = re.sub(r"\b201[cd](?=\w)|(?<=\w)201[cd]\b|\b201[cd]\b", '"', s)
    s = re.sub(r"(-?[\d.]+%) \( [\d.]+ % \)", r"\1", s)                   # "8% ( 8 % )" -> "8%"
    s = re.sub(r"-([\d.]+) \( \1 \)", r"-\1", s)                          # "-5 ( 5 )" -> "-5"
    s = re.sub(r" ([,.;:?)])", r"\1", s.replace("( ", "(")).replace("$ ", "$")
    return re.sub(r"\s+", " ", s).strip()


def finish(src, out):
    """Viết lại bản dịch theo kiểu FinQA và kiểm số. Trả về (câu, đủ số hay không). src: câu đã clean."""
    need = Counter(re.findall(NUM, src))
    def fix(m):
        t = m[0]
        for v in (t, t.replace(",", ""), vn_number(t), t.replace(".", "").replace(",", ".")):
            if v in need:
                return v
        return t
    t = normalize(re.sub(r"\d[\d.,]*\d|\d", fix, out))
    have = Counter(re.findall(NUM, t))
    return t, bool(t) and all(have[n] >= 1 for n in need) and len(t) < 6 * len(src) + 40


class Translator:
    def __init__(self, cache):
        self.path, self.cache = cache, {}
        if cache.exists():
            for line in cache.read_text(encoding="utf-8").splitlines():
                r = json.loads(line)
                self.cache[r["s"]] = r
        self.model = None

    def _load(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, dtype=torch.bfloat16).to(self.device).eval()

    @torch.no_grad()
    def _generate(self, texts, beams):
        enc = self.tok(["<2vi> " + t for t in texts], return_tensors="pt", padding=True, truncation=True, max_length=400).to(self.device)
        out = self.model.generate(**enc, num_beams=beams, do_sample=False, max_new_tokens=int(enc["input_ids"].shape[1] * 1.8) + 24)
        return self.tok.batch_decode(out, skip_special_tokens=True)

    def _safe(self, texts, beams):
        """Như _generate, nhưng thiếu bộ nhớ thì chia đôi lô rồi dịch từng nửa (card dùng chung nên chỗ trống thay đổi)."""
        try:
            return self._generate(texts, beams)
        except torch.OutOfMemoryError:
            if len(texts) == 1:
                raise
        torch.cuda.empty_cache()                                   # ngoài khối except, để bộ nhớ của lô hỏng được trả lại
        n = len(texts) // 2
        return self._safe(texts[:n], beams) + self._safe(texts[n:], beams)

    def run(self, texts, beams, tokens=6000, name=""):
        """Dịch mọi câu chưa có trong cache, câu dài trước để biết ngay nếu thiếu bộ nhớ."""
        todo = sorted({t for t in texts if t not in self.cache}, key=len, reverse=True)
        if not todo:
            return
        if self.model is None:
            self._load()
        t0, done, retry = time.time(), 0, []
        with open(self.path, "a", encoding="utf-8") as f:
            def save(s, t, ok, how):
                self.cache[s] = r = {"s": s, "t": t if ok else s, "ok": ok, "how": how}
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            def batches(items, tokens):
                i = 0
                while i < len(items):
                    n = max(1, min(256, int(tokens / (len(clean(items[i])) / 3 + 12))))
                    yield items[i:i + n]
                    i += n
            for batch in batches(todo, tokens // beams):
                src = [clean(s) for s in batch]
                for s, c, o in zip(batch, src, self._safe(src, beams)):
                    t, ok = finish(c, o)
                    save(s, t, True, f"beam{beams}") if ok else retry.append(s)
                done += len(batch)
                if done // 4000 != (done - len(batch)) // 4000:
                    f.flush()
                    print(f"  {name}: {done}/{len(todo)}, {done / (time.time() - t0):.0f} câu/s, cần dịch lại {len(retry)}", flush=True)
            for batch in batches(retry, tokens // 8):
                src = [clean(s) for s in batch]
                for s, c, o in zip(batch, src, self._safe(src, 5)):
                    t, ok = finish(c, o)
                    save(s, t, ok, "beam5" if ok else "giữ tiếng Anh")
        bad = sum(not self.cache[s]["ok"] for s in todo)
        print(f"{name}: {len(todo)} câu, {time.time() - t0:.0f} s, dịch lại {len(retry)}, giữ tiếng Anh {bad}", flush=True)

    def __call__(self, s):
        return self.cache[s]["t"]


def has_words(s):
    return bool(re.search(r"[a-z]{2}", s))


def translate_entry(e, tr):
    """Bản tiếng Việt của một câu FinQA; tên dòng trong phép tính trên bảng cũng đổi theo."""
    cell = lambda c: tr(c) if has_words(c) else c
    table = [[cell(c) for c in r] for r in e["table"]]
    names = {r[0]: t[0] for r, t in zip(e["table"], table)}
    steps = [(op, names.get(a, a) if op in TABLE_OPS else a, b) for op, a, b in parse(e["qa"]["program"])]
    return {"id": e["id"], "question": tr(e["qa"]["question"]), "pre_text": [cell(t) for t in e["pre_text"]],
            "post_text": [cell(t) for t in e["post_text"]], "table": table, "program": to_text(steps)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,valid,test")
    ap.add_argument("--limit", type=int, default=0, help="chỉ dịch N câu đầu mỗi tập và in ra để xem")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    data = {s: load_finqa(s)[: args.limit or None] for s in args.splits.split(",")}
    every = [e for d in data.values() for e in d]
    tr = Translator(OUT / "cache.jsonl")
    tr.run([e["qa"]["question"] for e in every], beams=4, name="câu hỏi")
    tr.run([c for e in every for r in e["table"] for c in r if has_words(c)], beams=4, name="tên dòng, tên cột")
    tr.run([t for e in every for t in e["pre_text"] + e["post_text"] if has_words(t)], beams=1, name="câu chữ")
    for s, d in data.items():
        out = [translate_entry(e, tr) for e in d]
        if args.limit:
            for v, e in list(zip(out, d))[:12]:
                print(f"\n{e['qa']['question']}\n  -> {v['question']}\n  bảng: {v['table'][:3]}\n  {e['qa']['program']} -> {v['program']}")
                print("  chữ:", (e["pre_text"] + ["-"])[0][:200], "\n    ->", (v["pre_text"] + ["-"])[0][:220])
        else:
            (OUT / f"{FILES[s]}.json").write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
            print(f"{s}: {len(out)} câu -> {FILES[s]}.json", flush=True)


if __name__ == "__main__":
    main()
