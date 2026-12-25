"""Ghi lại mỗi lần train vào một thư mục riêng, để ai cũng xem lại và chạy lại được.

runs/
├── INDEX.md                      # bảng tổng hợp mọi lần train (tự sinh, không sửa tay)
└── <YYYYMMDD-HHMMSS>_<tên>/
    ├── config.json               # lệnh chạy, siêu tham số, môi trường, trạng thái
    ├── input.json                # model gốc, file dữ liệu + sha256, số câu/cặp, một ví dụ đầu vào
    ├── output.json               # checkpoint nào được giữ, ở epoch nào, vì sao, sha256
    ├── eval.json                 # điểm valid từng epoch + điểm do evaluate.py chấm
    └── checkpoint/               # trọng số + tokenizer của epoch tốt nhất
"""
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

RUNS = ROOT / "runs"
METRICS = ("nDCG@10", "MRR@10", "P@1")
DATA_FILES = ("pickle/train_set_50.pickle", "pickle/valid_set_50.pickle",
              "id_to_text/qid_to_text.pickle", "id_to_text/docid_to_text.pickle")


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
                           for f in DATA_FILES],
            "n_train_questions": len(train),
            "n_valid_questions": len(valid),
            "n_train_pairs_per_epoch": len(pairs),
            "n_positive_pairs": sum(y for _, _, y in pairs),
            "format": "[CLS] câu hỏi [SEP] đoạn trả lời [SEP] -> nhãn 1 (đúng) / 0 (sai)",
            "example": {"question": q, "passage": p[:300], "label": y},
        })

    def log_epoch(self, rec):
        self.eval["valid_per_epoch"].append(rec)
        self._save()

    def log_best(self, epoch, value):
        self.output = {"checkpoint": "checkpoint/", "best_epoch": epoch,
                       "selected_by": "valid nDCG@10 cao nhất", "valid_nDCG@10": value}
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


def _scores(d, prefix=""):
    return " / ".join(f"{d[prefix + m]:.3f}" for m in METRICS) if d else "–"


def update_index():
    """Sinh lại runs/INDEX.md từ các file json (mới nhất ở trên)."""
    base = {s: read_json(ROOT / "results" / f"bm25-baseline_{s}.json") for s in ("valid", "test")}
    lines = ["# Các lần train", "",
             "File này do `src/tracking.py` tự sinh, **không sửa tay**. Điểm ghi theo thứ tự "
             "nDCG@10 / MRR@10 / P@1. Lần chạy loại \"thử\" chỉ để kiểm tra code, không dùng để so sánh.", "",
             "| Run | Loại | Trạng thái | Model gốc | epoch · lr · batch · max_len · neg | Epoch tốt nhất "
             "| Valid | Test | Phút |",
             "|---|---|---|---|---|---|---|---|---|",
             f"| *mốc BM25* | | | | | | {_scores(base['valid'])} | {_scores(base['test'])} | |"]
    for cfg_path in sorted(RUNS.glob("*/config.json"), reverse=True):
        c = read_json(cfg_path)
        if "run_id" not in c:
            continue
        h, ev, out = c["hyperparameters"], read_json(cfg_path.parent / "eval.json"), read_json(cfg_path.parent / "output.json")
        best = next((r for r in ev.get("valid_per_epoch", []) if r["epoch"] == out.get("best_epoch")), None)
        minutes = f"{c['duration_s'] / 60:.1f}" if c.get("duration_s") is not None else "–"
        lines.append(
            f"| [{c['run_id']}]({c['run_id']}/) | {c['kind']} | {c['status']} | {h['model']} "
            f"| {h['epochs']} · {h['lr']:g} · {h['batch_size']} · {h['max_len']} · {h['neg_per_pos']} "
            f"| {out.get('best_epoch', '–')} | {_scores(best, 'valid_')} "
            f"| {_scores(ev.get('evaluations', {}).get('test'))} | {minutes} |")
    RUNS.mkdir(exist_ok=True)
    (RUNS / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
