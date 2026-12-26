"""Ghi lại mỗi lần train vào một thư mục riêng, để ai cũng xem lại và chạy lại được.

runs/
├── INDEX.md                      # bảng tổng hợp mọi lần train (tự sinh, không sửa tay)
└── <YYYYMMDD-HHMMSS>_<tên>/
    ├── config.json               # lệnh chạy, siêu tham số, môi trường, trạng thái
    ├── input.json                # model gốc, file dữ liệu + sha256, số câu/cặp, một ví dụ đầu vào
    ├── output.json               # checkpoint nào được giữ, ở epoch nào, vì sao, sha256
    ├── eval.json                 # điểm valid từng epoch + điểm do evaluate.py chấm
    └── checkpoint/               # trọng số + tokenizer của epoch tốt nhất

Run bị ngắt đột ngột (mất điện, khởi động lại máy) không tự ghi được trạng thái cuối. Đóng nó bằng:
    python src/tracking.py --close <run_id> --reason "máy khởi động lại"
"""
import argparse
import hashlib
import json
import platform
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import transformers
from huggingface_hub import try_to_load_from_cache

from data import DATA, ROOT
from metrics import TASK_METRICS

RUNS = ROOT / "runs"
METRICS = TASK_METRICS["fiqa"]
_FINQA = ("finqa/train.json", "finqa/dev.json")
_MULTI = tuple(f"{d}/{s}.json" for d in ("finqa", "finqa_vi", "vi_native") for s in ("train", "dev"))
# Mỗi loại bài toán: tên trong INDEX.md, metric, file dữ liệu, mốc so sánh trong results/
TASKS = {
    "fiqa": {"title": "FiQA: xếp hạng câu trả lời", "metrics": METRICS, "baseline": "bm25-baseline",
             "files": ("pickle/train_set_50.pickle", "pickle/valid_set_50.pickle",
                       "id_to_text/qid_to_text.pickle", "id_to_text/docid_to_text.pickle")},
    "finqa": {"title": "FinQA: tìm dòng chứng cứ trong trang báo cáo", "metrics": TASK_METRICS["finqa"],
              "baseline": "finqa-bm25", "files": _FINQA},
    "finqa-gen": {"title": "FinQA: sinh phép tính ra đáp số", "metrics": ("ExeAcc", "ProgAcc"), "baseline": None, "files": _FINQA},
    "vi-en": {"title": "Dịch câu hỏi Việt sang Anh", "metrics": ("WordF1",), "baseline": None, "files": ["finqa/train.json", "finqa/dev.json", "finqa_vi/train.json", "finqa_vi/dev.json"]},
    "finqa-m": {"title": "Tìm dòng, tiếng Anh và tiếng Việt (trung bình các bản ngôn ngữ, không so với bảng tiếng Anh)", "metrics": TASK_METRICS["finqa"],
                "baseline": None, "files": _MULTI},
    "finqa-gen-m": {"title": "Tính đáp số, tiếng Anh và tiếng Việt (trung bình các bản ngôn ngữ, không so với bảng tiếng Anh)", "metrics": ("ExeAcc", "ProgAcc"),
                    "baseline": None, "files": _MULTI},
}


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def hf_commit(model):
    """Commit của model trên Hugging Face, suy từ đường dẫn cache .../snapshots/<commit>/config.json."""
    path = None if Path(model).exists() else try_to_load_from_cache(model, "config.json")
    return Path(path).parent.name if isinstance(path, str) else None


def _now():
    return datetime.now().isoformat(timespec="seconds")


class Run:
    """Một lần train. Thư mục luôn mới nên không bao giờ ghi đè kết quả cũ."""

    def __init__(self, name, args):
        if not re.fullmatch(r"[\w.-]+", name):
            raise ValueError(f"--name chỉ gồm chữ, số, '.', '_', '-': {name!r}")
        self.task = args.get("data", "fiqa")
        self.id = f"{datetime.now():%Y%m%d-%H%M%S}_{name}"
        self.dir = RUNS / self.id
        self.dir.mkdir(parents=True)
        self.checkpoint = self.dir / "checkpoint"
        self._t0 = time.time()
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        self.config = {
            "run_id": self.id,
            "status": "đang chạy",
            "kind": f"thử ({args['limit']} câu)" if args.get("limit") else "đầy đủ",
            "started_at": _now(),
            "finished_at": None,
            "duration_s": None,
            "command": "python " + " ".join(sys.argv),
            "hyperparameters": args,
            "environment": {"python": platform.python_version(), "torch": torch.__version__,
                            "transformers": transformers.__version__, "gpu": gpu},
        }
        self.eval = {"valid_per_epoch": [], "evaluations": {}}
        self.output = {}
        self._save()

    def _save(self):
        write_json(self.dir / "config.json", self.config)
        write_json(self.dir / "eval.json", self.eval)
        update_index()

    def log_input(self, base_model, train, valid, pairs):
        q, p, y = pairs[0]
        write_json(self.dir / "input.json", {
            "base_model": {"name": base_model, "hf_commit": hf_commit(base_model)},
            "data_files": [{"path": f"data/{f}", "bytes": (DATA / f).stat().st_size, "sha256": sha256(DATA / f)}
                           for f in TASKS[self.task]["files"] if (DATA / f).exists()],
            "n_train_questions": len(train),
            "n_valid_questions": len(valid),
            "n_train_pairs_per_epoch": len(pairs),
            "n_positive_pairs": sum(y for _, _, y in pairs),
            "format": "[CLS] câu hỏi [SEP] đoạn trả lời [SEP] -> nhãn 1 (đúng) / 0 (sai)",
            "example": {"question": q, "passage": p[:300], "label": y},
        })

    def log_custom_input(self, base_model, extra_files, info):
        """Đầu vào của bài toán không phải dạng cặp (ví dụ sinh phép tính). extra_files: đường dẫn tính từ gốc dự án."""
        files = [f"data/{f}" for f in TASKS[self.task]["files"] if (DATA / f).exists()] + list(extra_files)
        write_json(self.dir / "input.json", {
            "base_model": {"name": base_model, "hf_commit": hf_commit(base_model)},
            "data_files": [{"path": f, "bytes": (ROOT / f).stat().st_size, "sha256": sha256(ROOT / f)} for f in files], **info})

    def guard(self, fn):
        """Chạy fn và luôn ghi trạng thái cuối, kể cả khi lỗi hoặc bị dừng."""
        try:
            fn()
        except KeyboardInterrupt:
            self.finish("dừng giữa chừng")
            raise
        except Exception as e:
            self.finish("lỗi", f"{type(e).__name__}: {e}")
            raise
        self.finish("xong")

    def log_epoch(self, rec):
        self.eval["valid_per_epoch"].append(rec)
        self._save()

    def log_best(self, epoch, value, metric="nDCG@10"):
        self.output = {"checkpoint": "checkpoint/", "best_epoch": epoch,
                       "selected_by": f"valid {metric} cao nhất", f"valid_{metric}": value}
        write_json(self.dir / "output.json", self.output)

    def finish(self, status, error=None):
        self.config.update(status=status, finished_at=_now(), duration_s=round(time.time() - self._t0))
        if error:
            self.config["error"] = error
        if self.output:
            self.output["files"] = [{"name": f.name, "bytes": f.stat().st_size, "sha256": sha256(f)}
                                    for f in sorted(self.checkpoint.iterdir())]
            write_json(self.dir / "output.json", self.output)
        self._save()


def record_eval(model_path, key, result):
    """Nếu model là checkpoint của một run thì ghi điểm vào eval.json của run đó."""
    run_dir = Path(model_path).resolve().parent
    if run_dir.parent != RUNS.resolve() or not (run_dir / "config.json").exists():
        return False
    ev = read_json(run_dir / "eval.json")
    ev.setdefault("evaluations", {})[key] = {"evaluated_at": _now(), **result}
    write_json(run_dir / "eval.json", ev)
    update_index()
    return True


def _scores(d, metrics, prefix=""):
    return " / ".join(f"{d[prefix + m]:.3f}" for m in metrics) if d else "–"


def _row(cfg_path, c, metrics):
    h, ev, out = c["hyperparameters"], read_json(cfg_path.parent / "eval.json"), read_json(cfg_path.parent / "output.json")
    best = next((r for r in ev.get("valid_per_epoch", []) if r["epoch"] == out.get("best_epoch")), None)
    minutes = f"{c['duration_s'] / 60:.1f}" if c.get("duration_s") is not None else "–"
    return (f"| [{c['run_id']}]({c['run_id']}/) | {c['kind']} | {c['status']} | {h['model']} "
            f"| {h['epochs']} · {h['lr']:g} · {h['batch_size']} · {h.get('max_len', '–')} · {h.get('neg_per_pos', '–')} "
            f"| {out.get('best_epoch', '–')} | {_scores(best, metrics, 'valid_')} "
            f"| {_scores(ev.get('evaluations', {}).get('test'), metrics)} | {minutes} |")


def update_index():
    """Sinh lại runs/INDEX.md từ các file json: mỗi bài toán một bảng, mới nhất ở trên."""
    runs = [(p, c) for p in sorted(RUNS.glob("*/config.json"), reverse=True) if "run_id" in (c := read_json(p))]
    lines = ["# Các lần train", "",
             "File này do `src/tracking.py` tự sinh, **không sửa tay**. Lần chạy loại \"thử\" chỉ để kiểm tra code, "
             "không dùng để so sánh."]
    for task, t in TASKS.items():
        rows = [_row(p, c, t["metrics"]) for p, c in runs if c["hyperparameters"].get("data", "fiqa") == task]
        base = {s: read_json(ROOT / "results" / f"{t['baseline']}_{s}.json") for s in ("valid", "test")} if t["baseline"] else {}
        if not rows:
            continue
        lines += ["", f"## {t['title']}", "", f"Điểm ghi theo thứ tự {' / '.join(t['metrics'])}.", "",
                  "| Run | Loại | Trạng thái | Model gốc | epoch · lr · batch · max_len · neg | Epoch tốt nhất | Valid | Test | Phút |",
                  "|---|---|---|---|---|---|---|---|---|"]
        if base:
            lines.append(f"| *mốc BM25* | | | | | | {_scores(base['valid'], t['metrics'])} | {_scores(base['test'], t['metrics'])} | |")
        lines += rows
    RUNS.mkdir(exist_ok=True)
    (RUNS / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def close_interrupted(run_id, reason):
    """Ghi "dừng giữa chừng" cho run bị ngắt đột ngột. Giữ nguyên điểm và checkpoint đã có; không biết giờ dừng nên để trống."""
    d = RUNS / run_id
    c = read_json(d / "config.json")
    if c.get("status") != "đang chạy":
        raise SystemExit(f"{run_id}: trạng thái là {c.get('status')!r}, chỉ đóng được run \"đang chạy\"")
    write_json(d / "config.json", {**c, "status": "dừng giữa chừng", "error": reason})
    update_index()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--close", required=True, metavar="RUN_ID", help="chỉ dùng khi chắc chắn run đó không còn chạy")
    ap.add_argument("--reason", required=True)
    a = ap.parse_args()
    close_interrupted(a.close, a.reason)
    print("đã đóng", a.close)
