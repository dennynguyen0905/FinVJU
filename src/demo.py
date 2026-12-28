"""Giao diện demo trong trình duyệt. Hai chế độ:
    - Báo cáo PDF: gửi file báo cáo tài chính tiếng Anh hoặc tiếng Việt (cả bản quét ảnh), hỏi bằng một trong hai thứ tiếng,
      nhận đáp số kèm dòng và trang trích dẫn.
    - FiQA: hỏi về tài chính cá nhân, nhận đoạn trả lời có sẵn.

    python src/demo.py                       # mở http://127.0.0.1:7860
    python src/demo.py --port 7861 --no_browser
    python src/demo.py --no_browser --public_host finqa.dtree.dev     # mở ra Internet qua Cloudflare Tunnel

Chỉ dùng thư viện chuẩn cho phần web và chỉ nghe trên máy này (127.0.0.1); người ngoài chỉ vào được qua tunnel.
Mỗi trình duyệt có một mã riêng trong cookie: chỉ thấy tài liệu và lịch sử của chính mình.
Lịch sử hỏi đáp lưu ở results/demo_history.jsonl, không commit. File PDF lưu trong trình duyệt của người dùng (IndexedDB);
máy chủ chỉ giữ phần chữ đã tách, trong bộ nhớ. Hết hạn hay khởi động lại thì trang tự gửi lại file khi cần.
Bản quét ảnh được đọc chữ ở một luồng nền, từng file một; trang hỏi tiến độ mỗi giây, đóng trang thì máy chủ thôi đọc.
"""
import argparse
import copy
import hashlib
import json
import queue
import random
import re
import threading
import time
import uuid
import webbrowser
from collections import deque
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote

import torch

from data import DATA, ROOT, load_split, load_texts
from ocr import Ocr
from pdf_report import ReportError, ScannedReport
from pdf_vi import VIETNAMESE
from program import to_formula
from report_qa import (Report, cached_ocr, compute, english_only, find_lines, in_words_of, load_generator, load_retriever, load_translator,
                       missing_years)
from rerank import score_pairs
from retrieve import BM25Retriever
from tracking import RUNS, TASKS, read_json

HISTORY = ROOT / "results" / "demo_history.jsonl"
PAGE = Path(__file__).with_name("demo.html")
VENDOR = Path(__file__).with_name("vendor")
TYPES = {".js": "text/javascript", ".mjs": "text/javascript", ".wasm": "application/wasm"}
# Danh sách chốt sẵn các file được phục vụ, nên đường dẫn lạ không với tới file khác trên máy
STATIC = {"/static/demo_viewer.js": Path(__file__).with_name("demo_viewer.js"),
          **{f"/static/{f.relative_to(VENDOR).as_posix()}": f for f in VENDOR.rglob("*") if f.is_file()}}
BASE_NAMES = {"ProsusAI/finbert": "FinBERT", "bert-base-uncased": "BERT-base",
              "cross-encoder/ms-marco-MiniLM-L-12-v2": "MiniLM MS MARCO", "FacebookAI/roberta-large": "RoBERTa-large",
              "FacebookAI/roberta-base": "RoBERTa-base", "BAAI/bge-reranker-v2-m3": "BGE-M3", "FacebookAI/xlm-roberta-large": "XLM-RoBERTa-large"}
ZERO_SHOT = "cross-encoder/ms-marco-MiniLM-L-12-v2"
LIMITS = {"candidates": (10, 200), "top_k": (1, 10), "max_len": (64, 512)}
REPORT_LIMITS = {"candidates": (50, 500), "facts": (1, 10), "top_k": (1, 10)}
MAX_PDF, MAX_PAGES = 60 * 1024 * 1024, 500
MAX_MODELS = 5                                # số model nằm trong bộ nhớ cùng lúc
MAX_SCANS, SCAN_HOURS, OCR_IDLE = 4, 24, 900  # số file ảnh quét xếp hàng, giữ chữ đã đọc bao lâu, bao nhiêu giây không dùng thì trả VRAM
MAX_HISTORY = 2000                            # tổng số câu lưu lại, bỏ câu cũ nhất
REPORT_HOURS, MY_REPORTS, MAX_REPORTS = 2, 8, 24     # giữ chữ đã tách bao lâu, mỗi người mấy tài liệu, cả máy chủ mấy tài liệu
MAX_ASKED = 5                                 # số tài liệu tối đa trong một câu hỏi
RATE = {"ask": (30, 60), "upload": (15, 60), "file": (20, 60)}   # mỗi địa chỉ mạng: số lần trong số giây (chỉ áp dụng khi mở ra Internet)
SAMPLES = {"apple": ("reports/apple-10k-2023.pdf", "Apple, 10-K năm 2023"),
           "berkshire": ("reports/berkshire-2023.pdf", "Berkshire Hathaway, báo cáo 2023"),
           "vinamilk": ("reports/vinamilk-2023.pdf", "Vinamilk, báo cáo hợp nhất 2023")}


class UserError(Exception):
    """Lỗi do đầu vào; nội dung được hiện thẳng cho người dùng."""


class MissingReports(Exception):
    """Máy chủ không còn giữ các tài liệu này; trang sẽ tự gửi lại rồi hỏi tiếp."""


def _metrics(d, metrics, prefix=""):
    return {m: d[prefix + m] for m in metrics if prefix + m in d} if d else None


def _lr(x):
    """2e-05 -> 2e-5"""
    return re.sub(r"e-0(\d)$", r"e-\1", f"{x:g}")


def list_models(task):
    """Mọi run đầy đủ còn checkpoint của một bài toán, kèm BM25 và MiniLM chưa train; tốt nhất trên valid đứng đầu."""
    if task.endswith("-m"):                                          # train cả Anh lẫn Việt; điểm hiện ra là trên bản tiếng Anh để so được với model kia
        out = _trained(task, TASKS[task]["metrics"], "_en")
        return [{**m, "langs": ["en", "vi"], "note": f"Anh + Việt, {m['note']}"} for m in out]
    metrics = TASKS[task]["metrics"]
    saved = lambda name: {s: _metrics(read_json(ROOT / "results" / f"{name}_{s}.json"), metrics) for s in ("valid", "test")}
    zero, where = {"fiqa": ("zero-shot-msmarco", "FiQA"), "finqa": ("finqa-zero-shot-msmarco", "FinQA")}.get(task, (None, "FinQA"))
    models = [] if zero is None else [
        {"id": "bm25", "name": "BM25", "note": "chỉ khớp từ khoá", "path": None, "train": None,
         "scores": saved(TASKS[task]["baseline"])},
        {"id": "zero-shot", "name": BASE_NAMES[ZERO_SHOT], "note": f"chưa train trên {where}", "path": ZERO_SHOT, "train": None,
         "scores": saved(zero)},
    ]
    return sorted([{**m, "langs": ["en"]} for m in models + _trained(task, metrics)], key=_first_score)


def _first_score(m):
    return -next(iter((m["scores"]["valid"] or {"": 0}).values()))


def _trained(task, metrics, suffix=""):
    """Các run đầy đủ còn checkpoint. suffix: hậu tố của bản ngôn ngữ cần lấy điểm."""
    models = []
    for p in RUNS.glob("*/config.json"):
        c, ckpt = read_json(p), p.parent / "checkpoint"
        h = c.get("hyperparameters", {})
        if h.get("data", "fiqa") != task or c.get("status") != "xong" or c.get("kind") != "đầy đủ" or not (ckpt / "config.json").exists():
            continue
        ev, out = read_json(p.parent / "eval.json"), read_json(p.parent / "output.json")
        best = next((r for r in ev["valid_per_epoch"] if r["epoch"] == out["best_epoch"]), None)
        models.append({
            "id": c["run_id"], "name": BASE_NAMES.get(h["model"], h["model"]),
            "note": f"đã train {h['epochs']} epoch, lr {_lr(h['lr'])}", "path": str(ckpt),
            "train": {"base": h["model"], "epochs": h["epochs"], "best_epoch": out["best_epoch"], "lr": _lr(h["lr"]),
                      "batch_size": h["batch_size"], "max_len": h["max_len"], "neg_per_pos": h.get("neg_per_pos"),
                      "top_facts": h.get("top_facts"), "retriever": h.get("retriever"), "minutes": round(c["duration_s"] / 60, 1)},
            "scores": {"valid": best and {m: best[f"valid_{m}{suffix}"] for m in metrics if f"valid_{m}{suffix}" in best},
                       "test": _metrics(ev.get("evaluations", {}).get("test"), metrics)},
        })
    return sorted(models, key=_first_score)


class Engine:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.qid2text, self.docid2text = load_texts()
        self.retriever = BM25Retriever(self.docid2text)
        self.models = {m["id"]: m for m in list_models("fiqa")}
        self.finders = {m["id"]: m for m in sorted(list_models("finqa") + list_models("finqa-m"), key=_first_score)}
        self.calculators = {m["id"]: m for m in sorted(list_models("finqa-gen") + list_models("finqa-gen-m"), key=_first_score)}
        self.translator = next(iter(_trained("vi-en", ("WordF1",))), None)       # dịch câu hỏi Việt sang Anh; chưa train thì None
        self.loaded = {}
        self.reports = {}                     # (sid, sha256 của file) -> {"report", "sample", "used"}; chỉ trong bộ nhớ
        self.samples_open = {}                # tên mẫu -> (sha256, Report); mọi người dùng chung
        self.reports_lock = threading.Lock()
        self.pdf_lock = threading.Lock()      # PDFium không chạy được trên nhiều luồng cùng lúc
        self.uploads = threading.BoundedSemaphore(2)
        self.ocr, self.ocr_used = Ocr(self.device), 0
        self.scans = {}                       # sha256 của file -> {"pages": chữ đã đọc, "used"}: gửi lại cùng file thì khỏi đọc lại
        self.jobs = {}                        # sha256 của file -> việc đọc ảnh quét đang chờ hoặc đang chạy
        self.scan_queue = queue.Queue()
        threading.Thread(target=self._scan_worker, daemon=True).start()
        threading.Thread(target=self._sweep, daemon=True).start()
        self.lock = threading.Lock()          # một lượt dùng GPU tại một thời điểm
        self.history_lock = threading.Lock()
        self.gold = {}                        # câu hỏi có trong FiQA -> đáp án đúng đã biết
        for split in ("train", "valid", "test"):
            for qid, pos, _ in load_split(split):
                self.gold.setdefault(self._key(self.qid2text[qid]), {"split": split, "ids": set()})["ids"].update(pos)
        self.samples = [self.qid2text[q] for q, _, _ in load_split("test")]

    @staticmethod
    def _key(q):
        return " ".join(q.lower().split())

    def _cached(self, m, load):
        """Nạp model khi cần; quá MAX_MODELS thì bỏ model lâu không dùng nhất. Phải giữ self.lock khi gọi."""
        if m["id"] in self.loaded:
            self.loaded[m["id"]] = self.loaded.pop(m["id"])        # đưa xuống cuối: vừa dùng
            return self.loaded[m["id"]]
        while len(self.loaded) >= MAX_MODELS:
            self.loaded.pop(next(iter(self.loaded)))
            torch.cuda.empty_cache()
        self.loaded[m["id"]] = load()
        return self.loaded[m["id"]]

    def ask(self, req, sid):
        question = self._question(req)
        if VIETNAMESE.search(question):
            raise UserError("Dữ liệu FiQA là tiếng Anh nên phần này chưa hiểu tiếng Việt. Hãy hỏi bằng tiếng Anh, hoặc chuyển sang phần Báo cáo PDF.")
        m = self.models.get(req.get("model"))
        if not m:
            raise UserError("Không tìm thấy model này. Hãy tải lại trang.")
        params = self._params(req, LIMITS)

        t0 = time.perf_counter()
        cands = self.retriever.search(question, params["candidates"])
        t_bm25 = time.perf_counter() - t0
        if not cands:
            raise UserError("Không đoạn nào khớp với câu hỏi. Hãy thử từ khác, bằng tiếng Anh.")
        ranked = [{"docid": d, "score": s, "bm25_rank": i} for i, (d, s) in enumerate(cands, 1)]
        t_rank = None
        if m["path"]:
            with self.lock:
                tok, net = self._cached(m, lambda: load_retriever(m["path"], self.device))
                t0 = time.perf_counter()
                scores = score_pairs(net, tok, [question] * len(cands), [self.docid2text[d] for d, _ in cands],
                                     self.device, params["max_len"])
                t_rank = time.perf_counter() - t0
            for r, s in zip(ranked, scores):
                r["score"] = s
            ranked.sort(key=lambda r: -r["score"])

        gold = self.gold.get(self._key(question))
        known = None
        if gold:
            final = next((i for i, r in enumerate(ranked, 1) if r["docid"] in gold["ids"]), None)
            known = {"split": gold["split"], "n_correct": len(gold["ids"]), "rank": final, "bm25_rank": min(
                (r["bm25_rank"] for r in ranked if r["docid"] in gold["ids"]), default=None)}
            for r in ranked:
                r["correct"] = r["docid"] in gold["ids"]
        entry = {"mode": "fiqa", "question": question,
                 "model": {"id": m["id"], "name": m["name"], "note": m["note"]}, "params": params,
                 "n_candidates": len(cands), "ms": {"bm25": round(t_bm25 * 1000), "rerank": t_rank and round(t_rank * 1000)},
                 "known": known, "results": ranked[: params["top_k"]]}
        return self.with_text(self._save(entry, sid))

    # ---------- báo cáo PDF ----------

    def _hold(self, sid, key, report, sample=None):
        """Giữ một tài liệu cho người dùng sid; bỏ tài liệu lâu không dùng nhất khi vượt giới hạn."""
        with self.reports_lock:
            def trim(match, limit):
                old = sorted((v["used"], k) for k, v in self.reports.items() if k != (sid, key) and match(k, v))
                for _, k in old[: max(0, len(old) - limit + 1)]:
                    self.reports.pop(k)
            trim(lambda k, v: k[0] == sid, MY_REPORTS)
            if not sample:                                         # tài liệu mẫu dùng chung nên không tốn thêm bộ nhớ
                trim(lambda k, v: not v["sample"], MAX_REPORTS)
            self.reports[sid, key] = {"report": report, "sample": sample, "used": time.time()}

    def _sweep(self):
        """Cứ 5 phút bỏ các báo cáo lâu không dùng khỏi bộ nhớ."""
        while True:
            time.sleep(300)
            self.drop_expired()

    def drop_expired(self):
        with self.reports_lock:
            for r in [r for r, v in self.reports.items() if time.time() - v["used"] > REPORT_HOURS * 3600]:
                self.reports.pop(r)
            for k in [k for k, j in self.jobs.items() if j["error"] and time.time() - j["seen"] > 600]:
                self.jobs.pop(k)
            for k in [k for k, v in self.scans.items() if time.time() - v["used"] > SCAN_HOURS * 3600]:
                self.scans.pop(k)
        if self.ocr.det is not None and time.time() - self.ocr_used > OCR_IDLE:
            with self.lock:
                self.ocr.unload()

    def _held(self, sid, key):
        """Tài liệu còn trong bộ nhớ và đúng là của sid, nếu có."""
        with self.reports_lock:
            v = self.reports.get((sid, key))
            if v:
                v["used"] = time.time()
        return v and v["report"]

    def add_report(self, pdf, name, sid):
        key = hashlib.sha256(pdf).hexdigest()
        report = self._held(sid, key)
        if not report:
            known = self.scans.get(key)
            try:
                with self.pdf_lock:
                    pages = known and iter(known["pages"].values())
                    report = Report(pdf, name, MAX_PAGES, ocr=pages and (lambda page: next(pages)))
            except ScannedReport as e:
                return self._start_scan(key, pdf, name, sid, e.n)
            if known:
                known["used"] = time.time()
            self._hold(sid, key, report)
        return self.report_info(key, report)

    # Đọc chữ trên ảnh quét mất vài giây một trang, lâu hơn thời gian Cloudflare chờ một yêu cầu, nên chạy nền và để trang hỏi tiến độ.

    def _start_scan(self, key, pdf, name, sid, n):
        with self.reports_lock:
            job = self.jobs.get(key)
            if job and not job["error"]:
                job["sids"][sid] = name
            else:
                if sum(not j["error"] for j in self.jobs.values()) >= MAX_SCANS:
                    raise UserError("Máy chủ đang đọc nhiều bản quét của người khác. Hãy thử lại sau ít phút.")
                job = self.jobs[key] = {"sids": {sid: name}, "done": 0, "total": n, "error": None, "seen": time.time()}
                self.scan_queue.put((key, pdf, job))
        return {"key": key, "reading": {"done": job["done"], "total": job["total"]}}

    def _scan_worker(self):
        while True:
            key, pdf, job = self.scan_queue.get()

            def progress(done, total):
                job.update(done=done, total=total)
                if not job["sids"] or time.time() - job["seen"] > 60:  # đã xoá file hoặc đóng trang
                    raise UserError("Đã dừng đọc file này.")

            def read(page):                                        # đang giữ pdf_lock; nhả ra trong lúc chạy model để người khác mở được file
                im, scale = self.ocr.picture(page)
                self.pdf_lock.release()
                try:
                    with self.lock:
                        self.ocr_used = time.time()
                        return self.ocr.read(im, scale)
                finally:
                    self.pdf_lock.acquire()

            try:
                with self.pdf_lock:
                    report = Report(pdf, "", MAX_PAGES, ocr=read, progress=progress)
                with self.reports_lock:
                    self.scans[key] = {"pages": report.scanned, "used": time.time()}
                    for k in sorted(self.scans, key=lambda k: self.scans[k]["used"])[:-40]:
                        self.scans.pop(k)
                for sid, name in list(job["sids"].items()):
                    mine = copy.copy(report)
                    mine.name = name
                    self._hold(sid, key, mine)
                with self.reports_lock:
                    self.jobs.pop(key, None)
            except (UserError, ReportError) as e:
                job["error"] = str(e)
            except Exception as e:
                print(f"lỗi đọc ảnh quét: {type(e).__name__}: {e}", flush=True)
                job["error"] = "Không đọc được bản quét này. Hãy thử lại sau ít phút."

    def report_status(self, key, sid):
        """Thông tin tài liệu nếu đã đọc xong, hoặc tiến độ nếu đang đọc."""
        with self.reports_lock:
            job = self.jobs.get(key)
            if job and sid in job["sids"]:
                job["seen"] = time.time()
                if not job["error"]:
                    return {"key": key, "reading": {"done": job["done"], "total": job["total"]}}
                job["sids"].pop(sid)
                if not job["sids"]:
                    self.jobs.pop(key)
                raise UserError(job["error"])
        report = self._held(sid, key)
        if not report:
            raise MissingReports([key])
        return self.report_info(key, report)

    def report_text(self, key, sid):
        """Chữ đã đọc của các trang ảnh quét, để khung xem tìm và chép được."""
        report = self._held(sid, key)
        if not report:
            raise MissingReports([key])
        return report.scanned

    def _sample(self, name):
        path, title = SAMPLES.get(name, (None, None)) if isinstance(name, str) else (None, None)
        if not path or not (DATA / path).exists():
            raise UserError("Không có báo cáo mẫu này.")
        return DATA / path, title

    def add_sample(self, req, sid):
        path, title = self._sample(req.get("key"))
        with self.pdf_lock:
            if req["key"] not in self.samples_open:
                pdf = path.read_bytes()
                self.samples_open[req["key"]] = (hashlib.sha256(pdf).hexdigest(), Report(pdf, title, ocr=cached_ocr(path, self.ocr.segments)))
        key, report = self.samples_open[req["key"]]
        self._hold(sid, key, report, sample=req["key"])
        return {**self.report_info(key, report), "sample": req["key"], "size": path.stat().st_size}

    def drop_report(self, key, sid):
        with self.reports_lock:
            self.reports.pop((sid, key), None)
            if key in self.jobs:
                self.jobs[key]["sids"].pop(sid, None)

    @staticmethod
    def report_info(key, r):
        return {"key": key, "name": r.name, "n_pages": r.n_pages, "n_lines": len(r.lines), "n_rows": sum(bool(x["row"]) for x in r.lines),
                "lang": r.lang, "n_scanned": len(r.scanned)}

    def _model(self, group, wanted, vietnamese):
        """Model theo lựa chọn của người dùng; "auto" là model điểm cao nhất hiểu được ngôn ngữ đang dùng."""
        if wanted == "auto":
            m = next((m for m in group.values() if not vietnamese or "vi" in m["langs"]), None)
        else:
            m = group.get(wanted)
        if m and vietnamese and "vi" not in m["langs"] and m["path"]:
            raise UserError(f"{m['name']} chỉ đọc được báo cáo tiếng Anh. Hãy chọn \"Tự chọn\" hoặc một model Anh + Việt.")
        return m

    def ask_report(self, req, sid):
        """Hỏi cùng một câu trên từng tài liệu đã chọn; mỗi tài liệu có đáp số và dòng trích riêng."""
        question, params = self._question(req), self._params(req, REPORT_LIMITS)
        keys = req.get("docs")
        if not isinstance(keys, list) or not keys:
            raise UserError("Hãy chọn ít nhất một tài liệu trước khi hỏi.")
        keys = list(dict.fromkeys(map(str, keys)))
        if len(keys) > MAX_ASKED:
            raise UserError(f"Mỗi câu hỏi chỉ đọc được tối đa {MAX_ASKED} tài liệu.")
        reports = {k: self._held(sid, k) for k in keys}
        if missing := [k for k, r in reports.items() if not r]:
            raise MissingReports(missing)
        vietnamese = any(r.lang == "vi" for r in reports.values()) or bool(VIETNAMESE.search(question)) and not self.translator
        finder = self._model(self.finders, req.get("finder"), vietnamese)
        calc = self._model(self.calculators, req.get("calculator"), vietnamese) if req.get("calculator") != "none" else None
        if not finder:
            raise UserError("Chưa có model tiếng Việt trên máy chủ này. Hãy hỏi bằng tiếng Anh trên báo cáo tiếng Anh." if vietnamese
                            else "Không tìm thấy model tìm dòng này. Hãy tải lại trang.")
        docs = [self._read(question, k, r, finder, calc, params) for k, r in reports.items()]
        if not any(d["results"] for d in docs):
            raise UserError("Không dòng nào trong tài liệu khớp với câu hỏi. Hãy thử từ khác.")
        brief = lambda m: {k: m[k] for k in ("id", "name", "note")}
        entry = {"mode": "report", "question": question, "params": params, "model": brief(finder), "calculator": calc and brief(calc), "docs": docs}
        return self.with_text(self._save(entry, sid))

    def _read(self, question, key, report, finder, calc, params):
        """Tìm dòng và tính đáp số trên một tài liệu."""
        res, t_calc, abstained = None, None, None
        with self.lock:
            net = self._cached(finder, lambda: load_retriever(finder["path"], self.device)) if finder["path"] else None
            gen = self._cached(calc, lambda: load_generator(calc["path"], self.device)[0]) if calc else None
            t0 = time.perf_counter()
            english, asked = None, question                        # hỏi tiếng Việt trên báo cáo tiếng Anh: dùng bản dịch của câu hỏi
            if self.translator and report.lang != "vi" and report.other_language(question):
                english = asked = self._cached(self.translator, lambda: load_translator(self.translator["path"], self.device))(question)
                english = asked = in_words_of(report, asked)
            elif report.lang != "vi" and not report.other_language(question):
                asked = in_words_of(report, question)
            found = find_lines(report, asked, net, self.device, params["candidates"])
            t_find = time.perf_counter() - t0
            if gen and found:
                t0 = time.perf_counter()
                facts = [x for x, _, _ in found[: params["facts"]]]
                res = compute(asked, facts, gen, self.device)
                if res is None and english_only(asked, facts) and (miss := missing_years(asked, facts)):
                    abstained = f"Không tìm thấy dữ liệu cho năm {', '.join(sorted(miss))} trong các dòng trích dẫn."
                t_calc = time.perf_counter() - t0
        used = set(res["used"]) if res else set()
        shown = found[: max(params["top_k"], params["facts"] if res else 0)]
        shown = [r for i, r in enumerate(shown) if i < params["top_k"] or r[0]["id"] in used]
        n = len(report.lines) if net and report.other_language(asked) else len(report.candidates(asked, params["candidates"]))
        return {**self.report_info(key, report), "n_candidates": n, "english": english, "abstained": abstained,
                "ms": {"find": round(t_find * 1000), "calc": None if t_calc is None else round(t_calc * 1000)},
                "result": res and {"answer": res["answer"], "formula": to_formula(res["program"]), "confidence": res["confidence"],
                                   "percent": self._is_percent(question, res), "unit": self._unit(report, res, question)},
                "results": [{"page": x["page"], "box": x["box"], "raw": x["raw"], "header": x.get("raw_header"), "unit": x.get("unit"),
                             "table": bool(x["row"]), "score": s, "bm25_rank": b, "used": x["id"] in used} for x, s, b in shown]}

    @staticmethod
    def _is_percent(question, res):
        """Đáp số là một tỷ lệ và câu hỏi hỏi phần trăm thì hiện thêm dạng %."""
        ops = [op for op, _, _ in res["program"]]
        asks = re.search(r"percent|%|portion|proportion|share of|rate|growth|margin|phần trăm|t[ỷỉ] lệ|t[ỷỉ] suất|t[ỷỉ] trọng|biên|tốc độ|tăng trưởng|chiếm", question, re.I)
        return bool(asks) and not isinstance(res["answer"], str) and ops[-1] == "divide" and abs(res["answer"]) < 20

    @staticmethod
    def _unit(report, res, question=""):
        """Đơn vị tiền của đáp số (cả tiếng Việt và tiếng Anh); None nếu đáp số là tỷ lệ, chỉ tiêu trên mỗi cổ phiếu hoặc các dòng khác đơn vị nhau."""
        op, _, b = res["program"][-1]
        units = {report.lines[i].get("unit") for i in res["used"] if report.lines[i].get("unit")}
        if isinstance(res["answer"], str) or len(units) != 1 or op in ("multiply", "exp") or (op == "divide" and not b.startswith("const_")):
            return None
        u = units.pop()
        if report.lang == "vi":
            return u or None
        if re.search(r"\bper\s+(?:[a-z]+\s+){0,3}share\b|\beps\b|\bemployees?\b|\bheadcount\b|\bshares\b", question, re.I):
            return None
        m = re.search(r"(?:dollars?\s+|\$\s*)?in\s+(?:millions|thousands|billions)", u, re.I)
        return m[0].lower() if m else None

    # ---------- dùng chung ----------

    @staticmethod
    def _question(req):
        question = " ".join(str(req.get("question", "")).split())
        if not question:
            raise UserError("Bạn chưa nhập câu hỏi.")
        if len(question) > 500:
            raise UserError("Câu hỏi dài quá 500 ký tự, hãy rút gọn lại.")
        return question

    @staticmethod
    def _params(req, limits):
        params = {}
        for k, (lo, hi) in limits.items():
            try:
                params[k] = min(hi, max(lo, int(req[k])))
            except (KeyError, TypeError, ValueError):
                raise UserError(f"Thông số {k} không hợp lệ.") from None
        return params

    def _save(self, entry, sid):
        entry = {"id": uuid.uuid4().hex, "sid": sid, "time": datetime.now().isoformat(timespec="seconds"), **entry}
        with self.history_lock:
            HISTORY.parent.mkdir(exist_ok=True)
            with open(HISTORY, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            if len(rows := self.history()) > MAX_HISTORY * 1.1:
                self._write_history(rows[-MAX_HISTORY:])
        return entry

    def with_text(self, entry):
        entry = {k: v for k, v in entry.items() if k != "sid"}
        if entry["mode"] == "report":
            return entry
        return {**entry, "results": [{**r, "text": self.docid2text[r["docid"]]} for r in entry["results"]]}

    def history(self):
        if not HISTORY.exists():
            return []
        return [json.loads(line) for line in HISTORY.read_text(encoding="utf-8").splitlines() if line.strip()]

    @staticmethod
    def _write_history(rows):
        HISTORY.write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in rows), encoding="utf-8")

    def history_summary(self, sid):
        with self.history_lock:
            rows = [e for e in self.history() if e.get("sid") == sid]
        first = lambda d: d["results"][0]["raw"] if d["results"] else ""
        return [{"id": e["id"], "time": e["time"], "question": e["question"], "model": e["model"], "mode": e["mode"],
                 **({"docs": [{"name": d["name"], "lang": d.get("lang", "en"), "result": d["result"], "line": first(d)[:120]} for d in e["docs"]]} if e["mode"] == "report"
                    else {"answer": self.docid2text[e["results"][0]["docid"]][:160]})} for e in reversed(rows)]

    def history_get(self, entry_id, sid):
        with self.history_lock:
            e = next((e for e in self.history() if e["id"] == entry_id and e.get("sid") == sid), None)
        return e and self.with_text(e)

    def history_delete(self, sid, entry_id=None):
        """Xoá một mục, hoặc mọi mục của người dùng sid nếu không nêu id."""
        with self.history_lock:
            self._write_history([e for e in self.history() if e.get("sid") != sid or (entry_id and e["id"] != entry_id)])

    def speaks_vietnamese(self):
        return any("vi" in m["langs"] for m in self.finders.values()) and any("vi" in m["langs"] for m in self.calculators.values())

    def state(self):
        gpu = torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"
        public = lambda ms: [{k: v for k, v in m.items() if k != "path"} for m in ms.values()]
        return {"device": gpu, "n_docs": len(self.docid2text), "limits": LIMITS, "report_limits": REPORT_LIMITS,
                "models": public(self.models), "finders": public(self.finders), "calculators": public(self.calculators),
                "samples": [{"key": k, "name": n} for k, (f, n) in SAMPLES.items() if (DATA / f).exists() and (k != "vinamilk" or self.speaks_vietnamese())],
                "vietnamese": self.speaks_vietnamese(), "translates": bool(self.translator),
                "max_asked": MAX_ASKED, "max_mb": MAX_PDF >> 20,
                # Cloudflare bắt trình duyệt nhớ file .js vài giờ, nên đường dẫn phải đổi theo nội dung
                "viewer": hashlib.sha256(STATIC["/static/demo_viewer.js"].read_bytes()).hexdigest()[:12]}


class RateLimit:
    """Đếm số lần gọi gần đây của từng địa chỉ mạng."""

    def __init__(self):
        self.calls, self.lock = {}, threading.Lock()

    def allow(self, who, kind):
        n, seconds = RATE[kind]
        now = time.monotonic()
        with self.lock:
            if len(self.calls) > 5000:
                self.calls = {k: q for k, q in self.calls.items() if q and now - q[-1] < 60}
            q = self.calls.setdefault((who, kind), deque())
            while q and now - q[0] > seconds:
                q.popleft()
            if len(q) >= n:
                return False
            q.append(now)
            return True


class Handler(BaseHTTPRequestHandler):
    engine, public_host, limit = None, None, RateLimit()
    timeout = 60                                                  # kết nối treo quá 60 giây thì bỏ
    CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline' 'wasm-unsafe-eval'; style-src 'self' 'unsafe-inline'; "
           "img-src 'self' data: blob:; font-src 'self' data:; "
           "frame-ancestors 'none'; base-uri 'none'; form-action 'self'")

    def log_message(self, *args):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8", cache="no-store"):
        data = body if isinstance(body, bytes) else json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        for k, v in {"Content-Type": ctype, "Content-Length": str(len(data)), "Cache-Control": cache,
                     "Content-Security-Policy": self.CSP, "X-Content-Type-Options": "nosniff", "Referrer-Policy": "no-referrer",
                     "X-Robots-Tag": "noindex, nofollow"}.items():
            self.send_header(k, v)
        if self.new_sid and cache == "no-store":
            self.send_header("Set-Cookie", f"sid={self.sid}; Path=/; Max-Age={30 * 86400}; HttpOnly; SameSite=Lax"
                             + ("; Secure" if self.public else ""))
        self.end_headers()
        self.wfile.write(data)

    def _handle(self, route):
        host, origin = self.headers.get("Host", ""), self.headers.get("Origin")
        self.public = bool(self.public_host) and host == self.public_host
        m = re.search(r"(?:^|;\s*)sid=([0-9a-f]{32})(?:;|$)", self.headers.get("Cookie", ""))
        self.sid, self.new_sid = (m[1], False) if m else (uuid.uuid4().hex, True)
        # Chỉ nhận đúng tên miền của demo, và chặn trang web lạ gọi vào qua trình duyệt của người dùng
        home = f"{'https' if self.public else 'http'}://{host}"
        if not (self.public or host.rsplit(":", 1)[0] in ("127.0.0.1", "localhost")) or (origin and origin != home):
            self.new_sid = False
            return self._send(403, {"error": "Chỉ dùng được từ chính trang demo."})
        try:
            route(self.path.split("?")[0].rstrip("/") or "/")
        except (UserError, ReportError) as e:
            self._send(400, {"error": str(e)})
        except MissingReports as e:
            self._send(409, {"error": "Máy chủ không còn giữ tài liệu này. Hãy hỏi lại.", "missing": e.args[0]})
        except (ConnectionError, TimeoutError):                     # người dùng đóng trang giữa chừng
            self.close_connection = True
        except Exception as e:  # lỗi thật: in ra console, báo ngắn gọn trên trang
            print(f"lỗi {self.command} {self.path}: {type(e).__name__}: {e}", flush=True)
            self._send(500, {"error": "Máy chủ gặp lỗi khi xử lý. Hãy thử lại."})

    def _slow_down(self, kind):
        who = self.headers.get("CF-Connecting-IP", "?") if self.public else None
        if who and not self.limit.allow(who, kind):
            raise UserError("Bạn thao tác hơi nhanh. Hãy đợi một phút rồi thử lại.")

    def do_GET(self):
        self._handle(self._get)

    def do_POST(self):
        self._handle(self._post)

    def do_DELETE(self):
        self._handle(self._delete)

    def _get(self, path):
        e = self.engine
        if path == "/":
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        elif path == "/api/state":
            self._send(200, e.state())
        elif path in STATIC:                                       # thư viện có số phiên bản trong đường dẫn nên cho trình duyệt nhớ lâu
            f = STATIC[path]
            self._send(200, f.read_bytes(), TYPES.get(f.suffix, "application/octet-stream"),
                       "public, max-age=604800, immutable" if VENDOR in f.parents else "no-cache")
        elif m := re.fullmatch(r"/api/report/sample/([a-z]{1,20})\.pdf", path):
            self._slow_down("file")
            self._send(200, e._sample(m[1])[0].read_bytes(), "application/pdf")
        elif m := re.fullmatch(r"/api/report/([0-9a-f]{64})(/text)?", path):
            self._send(200, (e.report_text if m[2] else e.report_status)(m[1], self.sid))
        elif path == "/api/samples":
            self._send(200, random.sample(e.samples, 3))
        elif path == "/api/history":
            self._send(200, e.history_summary(self.sid))
        elif path.startswith("/api/history/") and (entry := e.history_get(path.rsplit("/", 1)[1], self.sid)):
            self._send(200, entry)
        else:
            self._send(404, {"error": "Không tìm thấy mục này."})

    def _post(self, path):
        e = self.engine
        routes = {"/api/ask": e.ask, "/api/ask_report": e.ask_report, "/api/report/sample": e.add_sample}
        length = self.headers.get("Content-Length", "0")
        size = int(length) if length.isdecimal() else -1
        if path == "/api/report":
            self.close_connection = True                         # có thể không đọc hết phần thân nên phải đóng kết nối
            if self.headers.get("Content-Type") != "application/pdf" or not 0 < size <= MAX_PDF:
                raise UserError("File lớn quá 60 MB." if size > MAX_PDF else "Chỉ nhận file PDF.")
            self._slow_down("upload")
            if not e.uploads.acquire(timeout=20):
                raise UserError("Máy chủ đang đọc file của người khác. Hãy thử lại sau ít phút.")
            try:
                name = Path(unquote(self.headers.get("X-Filename", "bao-cao.pdf"))).name[:120]
                return self._send(200, e.add_report(self.rfile.read(size), name, self.sid))
            finally:
                e.uploads.release()
        if path not in routes:
            return self._send(404, {"error": "Không có đường dẫn này."})
        self._slow_down("ask")
        try:
            req = json.loads(self.rfile.read(min(max(size, 0), 20_000)))
        except ValueError:
            raise UserError("Yêu cầu không đúng định dạng.") from None
        if not isinstance(req, dict):
            raise UserError("Yêu cầu không đúng định dạng.")
        self._send(200, routes[path](req, self.sid))

    def _delete(self, path):
        if path == "/api/history":
            self.engine.history_delete(self.sid)
        elif path.startswith("/api/history/"):
            self.engine.history_delete(self.sid, path.rsplit("/", 1)[1])
        elif path.startswith("/api/report/"):
            self.engine.drop_report(path.rsplit("/", 1)[1], self.sid)
        else:
            return self._send(404, {"error": "Không có đường dẫn này."})
        self._send(200, {"ok": True})


class Server(ThreadingHTTPServer):
    allow_reuse_address = False  # trên Windows, để True thì hai chương trình chiếm chung một cổng mà không báo lỗi
    daemon_threads = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no_browser", action="store_true", help="không tự mở trình duyệt")
    ap.add_argument("--public_host", help="tên miền được phép truy cập qua Cloudflare Tunnel, vd finqa.dtree.dev")
    args = ap.parse_args()
    Handler.public_host = args.public_host
    try:
        server = Server(("127.0.0.1", args.port), Handler)
    except OSError:
        raise SystemExit(f"Cổng {args.port} đang bận, hãy chạy lại với --port khác.")
    print("đang nạp dữ liệu và dựng BM25...", flush=True)
    Handler.engine = Engine()
    url = f"http://127.0.0.1:{args.port}"
    print(f"sẵn sàng: {url}  (Ctrl+C để dừng)", flush=True)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.server_close()


if __name__ == "__main__":
    main()
