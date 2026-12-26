"""Model sinh phép tính: đọc câu hỏi + vài dòng chứng cứ, viết ra chương trình như "subtract(5829, 5735), divide(#0, 5735)".

Theo ý tưởng FinQANet (bài báo FinQA), viết lại gọn:
    - Encoder kiểu BERT đọc "[CLS] câu hỏi [SEP] các dòng chứng cứ [SEP]".
    - Decoder LSTM mỗi lần chọn MỘT lựa chọn trong: phép tính, hằng số, kết quả bước trước (#0, #1...),
      một số có trong đầu vào, hoặc tên một dòng bảng.
Model chỉ được trỏ vào số có thật trong đầu vào nên không thể bịa ra số.
"""
import json
import random
import re
from pathlib import Path

import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoTokenizer

from finqa import gold_lines, load_finqa, page_lines
from pdf_report import normalize
from program import MATH_OPS, OPS, TABLE_OPS, parse, to_number

LOOKUP = "value"   # value(x, none): câu hỏi chỉ tra một con số. FinQA không có, dự án thêm vào.
CONSTS = [f"const_{x}" for x in ("1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "100", "1000", "10000", "100000",
                                 "1000000", "10000000", "1000000000", "m1")]
MAX_STEPS = 6
REFS = [f"#{i}" for i in range(MAX_STEPS)]
FIXED = ["EOF", *OPS, LOOKUP, "none", *CONSTS, *REFS]   # lựa chọn cố định, đứng trước các lựa chọn lấy từ đầu vào
IDX = {t: i for i, t in enumerate(FIXED)}
_OPS_SLOT = [IDX["EOF"], *(IDX[o] for o in (*OPS, LOOKUP))]


# ---------- dữ liệu ----------

def make_example(question, facts, gold=None, table=(), answer=None):
    """facts: list[(câu, tên dòng bảng hoặc None)]. Trả về các từ và các lựa chọn lấy từ đầu vào."""
    q_words, c_words, spans = question.split(), [], []
    for text, row in facts:
        start = len(c_words)
        c_words += text.split()
        if row is not None:
            spans.append((row, start, len(c_words)))
    return {"q": q_words, "c": c_words, "rows": spans, "gold": gold, "table": table, "answer": answer}


def fact(e, lines, key):
    return lines[key], (e["table"][int(key[6:])][0] if key.startswith("table_") else None)


def in_order(keys):
    return sorted(keys, key=lambda k: (k.split("_")[0], int(k.split("_")[1])))


def finqa_examples(split, ranking_file, top_facts, train=False, seed=0, limit=0, lang="en"):
    """train: dòng đúng luôn có mặt, thêm dòng sai được chấm cao cho đủ top_facts. Còn lại: đúng top_facts dòng model tìm ra."""
    ranked = json.loads(Path(ranking_file).read_text(encoding="utf-8"))
    rng, out = random.Random(seed), []
    for e in load_finqa(split, lang)[: limit or None]:
        lines, top = page_lines(e), [d.split("#")[1] for d in ranked[e["id"]]]
        keys = top[:top_facts]
        if train:
            gold = gold_lines(e)
            pool = [k for k in top[: top_facts + 3] if k not in gold]
            keys = gold + rng.sample(pool, min(len(pool), max(0, top_facts - len(gold))))
        ex = make_example(e["qa"]["question"], [fact(e, lines, k) for k in in_order(keys)],
                          parse(e["qa"]["program"]), e["table"], e["qa"]["exe_ans"])
        out.append({**ex, "id": e["id"]})
    return out


TEMPLATES = ("what was the {row} in {col}?", "what is the {row} for {col}?", "what were {row} in {col}?",
             "how much was the {row} in {col}?", "what is the value of {row} as of {col}?", "{row} in {col}?")
TEMPLATES_VI = ("{row} của {col} là bao nhiêu?", "{row} trong {col} là bao nhiêu?", "{row} {col}?", "cho biết {row} {col}", "{col} {row} đạt bao nhiêu?")


def lookup_examples(split, top_facts, seed=0, limit=0, lang="en"):
    """Câu hỏi tra một con số, tự sinh từ bảng của FinQA: "what was the <dòng> in <cột>?" -> value(<ô>, none)."""
    rng, out, seen = random.Random(seed), [], set()
    for e in load_finqa(split, lang):
        header, rows = e["table"][0], e["table"][1:]
        cells = [(i, j) for i, r in enumerate(rows, 1) for j in range(1, min(len(r), len(header)))
                 if r[0].strip() and header[j].strip() and re.search(r"[a-z]", r[0])
                 and to_number(re.sub(r"^\$ ?", "", r[j]).split("(")[0].strip()) is not None]
        if e["filename"] in seen or not cells:
            continue
        seen.add(e["filename"])
        i, j = rng.choice(cells)
        value = re.sub(r"^\$ ?", "", e["table"][i][j]).split("(")[0].strip()
        lines = page_lines(e)
        others = [k for k in lines if k != f"table_{i}"]
        near = [k for k in others if k.startswith("table_")]
        n = max(0, top_facts - 1)
        keys = [f"table_{i}"] + rng.sample(near, min(len(near), n // 2 + n % 2))
        rest = [k for k in others if k not in keys]
        keys += rng.sample(rest, min(len(rest), top_facts - len(keys)))
        q = rng.choice(TEMPLATES if lang == "en" else TEMPLATES_VI).format(row=e["table"][i][0], col=header[j])
        q = q if lang == "en" else normalize(q)
        out.append({**make_example(q, [fact(e, lines, k) for k in in_order(keys)], [(LOOKUP, value, "none")],
                                   e["table"], to_number(value)), "id": f"{e['filename']}#lookup"})
    return out[: limit or None]


class Collator:
    def __init__(self, tok, max_len):
        self.tok, self.max_len = tok, max_len

    def __call__(self, batch):
        enc = self.tok([b["q"] for b in batch], [b["c"] for b in batch], is_split_into_words=True, padding=True,
                       truncation="only_second", max_length=self.max_len, return_tensors="pt")
        opts, spans, golds = [], [], []
        for n, b in enumerate(batch):
            words, seqs = enc.word_ids(n), enc.sequence_ids(n)
            pieces = {}
            for t, (w, s) in enumerate(zip(words, seqs)):
                if s is not None:
                    pieces.setdefault((s, w), []).append(t)
            o, sp = [], []
            for s, ws in enumerate((b["q"], b["c"])):
                for w, text in enumerate(ws):
                    if (s, w) in pieces and to_number(text) is not None:
                        o.append(("num", text))
                        sp.append((pieces[s, w][0], pieces[s, w][-1] + 1))
            for row, a, z in b["rows"]:
                inside = [t for w in range(a, z) for t in pieces.get((1, w), [])]
                if inside:
                    o.append(("row", row))
                    sp.append((inside[0], inside[-1] + 1))
            opts.append(o)
            spans.append(sp)
            golds.append(self._gold(b["gold"], o))
        m = max(1, max(map(len, opts)))
        span = torch.zeros(len(batch), m, 2, dtype=torch.long)
        kind = torch.zeros(len(batch), m, dtype=torch.long)       # 0 trống, 1 số, 2 dòng bảng
        for n, (o, sp) in enumerate(zip(opts, spans)):
            for i, ((k, _), s) in enumerate(zip(o, sp)):
                span[n, i], kind[n, i] = torch.tensor(s), 1 if k == "num" else 2
        out = {"enc": dict(enc), "span": span, "kind": kind, "opts": opts}
        if all(g is not None for g in golds) and golds:
            T = max(map(len, golds))
            y = torch.zeros(len(batch), T, len(FIXED) + m, dtype=torch.bool)   # mọi lựa chọn đúng ở từng bước
            for n, g in enumerate(golds):
                for t, ids in enumerate(g):
                    y[n, t, ids] = True
            out["target"] = y
        return out

    @staticmethod
    def _gold(gold, opts):
        """Mỗi bước là danh sách mọi lựa chọn đúng (một số có thể xuất hiện nhiều lần). None nếu không viết được."""
        if not gold or len(gold) > MAX_STEPS:
            return None
        seq = []
        for op, a, b in gold:
            seq.append([IDX[op]])
            for x in (a, b):
                kind = "row" if op in TABLE_OPS and x == a else "num"
                ids = [IDX[x]] if x in IDX else [len(FIXED) + i for i, o in enumerate(opts) if o == (kind, x)]
                if not ids:
                    return None
                seq.append(ids)
        return seq + [[IDX["EOF"]]]


# ---------- model ----------

class ProgramGenerator(nn.Module):
    def __init__(self, base, dropout=0.1, pretrained=True):
        super().__init__()
        self.base = base
        cfg = AutoConfig.from_pretrained(base)
        self.encoder = AutoModel.from_pretrained(base) if pretrained else AutoModel.from_config(cfg)
        d = cfg.hidden_size
        self.fixed = nn.Embedding(len(FIXED), d)
        self.kind = nn.Embedding(3, d)
        self.opt_in = nn.Sequential(nn.Linear(2 * d, d), nn.LayerNorm(d))
        self.ref = nn.Linear(d, d)
        self.lstm = nn.LSTMCell(d, d)
        self.att_enc, self.att_hist = nn.Linear(d, d), nn.Linear(d, d)
        self.out = nn.Sequential(nn.Linear(4 * d, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(dropout), nn.Linear(d, d))
        self.start = nn.Parameter(torch.zeros(d))
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.fixed.weight, std=0.5)
        nn.init.normal_(self.kind.weight, std=0.1)

    def encode(self, enc, span, kind):
        with torch.autocast(device_type=span.device.type, dtype=torch.bfloat16, enabled=span.device.type == "cuda"):
            h = self.encoder(**enc).last_hidden_state
        h = self.drop(h.float())
        n = torch.arange(len(h), device=h.device)[:, None]
        ends = torch.cat([h[n, span[..., 0]], h[n, (span[..., 1] - 1).clamp(min=0)]], -1)   # đầu và cuối của số/dòng
        opts = torch.cat([self.fixed.weight.expand(len(h), -1, -1), self.opt_in(ends) + self.kind(kind)], 1)
        return {"h": h, "mask": enc["attention_mask"].bool(), "opts": opts, "state": (h[:, 0], torch.zeros_like(h[:, 0])),
                "hist": h.new_zeros(len(h), 0, h.shape[-1]), "inp": self.start.expand(len(h), -1)}

    def step(self, s):
        """Điểm của mọi lựa chọn ở bước kế tiếp (chưa áp luật)."""
        hx, cx = self.lstm(self.drop(s["inp"]), s["state"])
        s["state"] = (hx, cx)
        def attend(q, mem, mask=None):
            w = (mem @ q[:, :, None]).squeeze(-1) / q.shape[-1] ** 0.5
            return (w.masked_fill(~mask, -1e9) if mask is not None else w).softmax(-1)[:, None].bmm(mem).squeeze(1)
        ctx = attend(self.att_enc(hx), s["h"], s["mask"])
        past = attend(self.att_hist(hx), s["hist"]) if s["hist"].shape[1] else torch.zeros_like(hx)
        q = self.out(torch.cat([hx, ctx, past, s["inp"]], -1))
        s["hist"] = torch.cat([s["hist"], q[:, None]], 1)
        return (s["opts"] @ q[:, :, None]).squeeze(-1) / q.shape[-1] ** 0.5

    def advance(self, s, choice, t):
        """Ghi nhận lựa chọn vừa chọn; hết một bước tính thì gắn nội dung vào ô #k."""
        s["inp"] = s["opts"][torch.arange(len(choice), device=choice.device), choice]
        k = t // 3
        if t % 3 == 2 and k < MAX_STEPS:
            add = torch.zeros_like(s["opts"])
            add[:, IDX[f"#{k}"]] = self.ref(s["hist"][:, -3:].mean(1))
            s["opts"] = s["opts"] + add
        return s

    @staticmethod
    def allowed(t, ops, kind):
        """Luật viết chương trình: vị trí t chỉ được chọn gì, tuỳ phép tính đang viết (ops: id phép tính)."""
        B, F = len(kind), len(FIXED)
        ok = torch.zeros(B, F + kind.shape[1], dtype=torch.bool, device=kind.device)
        if t % 3 == 0:
            ok[:, _OPS_SLOT] = True
            # phép tính không có gì để trỏ vào thì cấm ngay, nếu không chương trình bị cụt giữa chừng
            ok[:, IDX[TABLE_OPS[0]]: IDX[TABLE_OPS[-1]] + 1] = (kind == 2).any(1, keepdim=True)
            ok[:, IDX[LOOKUP]] = (kind == 1).any(1)
            if t == 0:
                ok[:, IDX["EOF"]] = False
            if t // 3 >= MAX_STEPS:
                ok[:] = False
                ok[:, IDX["EOF"]] = True
            return ok
        table = (ops >= IDX[TABLE_OPS[0]]) & (ops <= IDX[TABLE_OPS[-1]])
        look = ops == IDX[LOOKUP]
        math = ~table & ~look
        if t % 3 == 1:
            ok[:, F:] = torch.where(table[:, None], kind == 2, kind == 1)
        else:
            ok[:, F:] = math[:, None] & (kind == 1)
            ok[:, IDX["none"]] = ~math
        ok[:, IDX[CONSTS[0]]: IDX[CONSTS[-1]] + 1] = math[:, None]
        if t // 3:
            ok[:, IDX["#0"]: IDX["#0"] + t // 3] = math[:, None]
        return ok

    def loss(self, enc, span, kind, target):
        s, total = self.encode(enc, span, kind), 0.0
        ops = torch.zeros(len(kind), dtype=torch.long, device=kind.device)
        active = target.any(-1)
        for t in range(target.shape[1]):
            y, on = target[:, t], active[:, t]
            logits = self.step(s).masked_fill(~(self.allowed(t, ops, kind) | y), -1e9)
            logp = logits.log_softmax(-1)
            good = logp.masked_fill(~y, -1e9)
            total = total - torch.where(on, good.logsumexp(-1), torch.zeros_like(good[:, 0])).sum()
            choice = torch.where(on, good.argmax(-1), torch.zeros_like(ops))
            if t % 3 == 0:
                ops = choice
            s = self.advance(s, choice, t)
        return total / active.sum()

    @torch.no_grad()
    def generate(self, enc, span, kind, opts, beam=1):
        """list (mỗi câu một list [(điểm, chương trình)], tốt nhất trước). Beam search cho cả lô cùng lúc."""
        s = self.encode(enc, span, kind)
        B, K, dev = len(kind), beam, kind.device
        rep = lambda x: x.repeat_interleave(K, 0)
        s = {k: tuple(map(rep, v)) if k == "state" else rep(v) for k, v in s.items()}
        kd, ops = rep(kind), torch.zeros(B * K, dtype=torch.long, device=dev)
        score = torch.full((B, K), -1e9, device=dev)
        score[:, 0] = 0
        seqs, done, live = [[[] for _ in range(K)] for _ in range(B)], [[] for _ in range(B)], [True] * B
        for t in range(3 * MAX_STEPS + 1):
            logp = self.step(s).masked_fill(~self.allowed(t, ops, kd), -1e9).log_softmax(-1)
            V = logp.shape[-1]
            top = (score.view(-1, 1) + logp).view(B, K * V).topk(min(2 * K, K * V), 1)
            values, indices = top.values.tolist(), top.indices.tolist()
            plan = []
            for n in range(B):
                keep = []
                if live[n]:
                    for v, i in zip(values[n], indices[n]):
                        b, c = divmod(i, V)
                        if v < -1e8:
                            continue
                        if c == IDX["EOF"]:
                            done[n].append((v, seqs[n][b]))
                        elif len(keep) < K:
                            keep.append((v, b, c))
                    if not keep or (len(done[n]) >= K and max(d[0] for d in done[n]) >= keep[0][0]):
                        live[n] = False
                keep = keep if live[n] else []
                b0, c0 = (keep[0][1], keep[0][2]) if keep else (0, IDX["EOF"])
                keep += [(-1e9, b0, c0)] * (K - len(keep))
                plan.append(keep)
                seqs[n] = [seqs[n][b] + [c] for _, b, c in keep]
            if not any(live):
                break
            pick = torch.tensor([n * K + b for n, k in enumerate(plan) for _, b, _ in k], device=dev)
            ch = torch.tensor([c for k in plan for _, _, c in k], device=dev)
            score = torch.tensor([[v for v, _, _ in k] for k in plan], device=dev)
            s = {k: tuple(x[pick] for x in v) if k == "state" else v[pick] for k, v in s.items()}
            ops = ch if t % 3 == 0 else ops[pick]
            s = self.advance(s, ch, t)
        out = []
        for n in range(B):
            name = lambda c: FIXED[c] if c < len(FIXED) else opts[n][c - len(FIXED)][1]
            out.append([(v, [tuple(name(c) for c in q[i:i + 3]) for i in range(0, len(q), 3)])
                        for v, q in sorted(done[n], key=lambda d: -d[0])])
        return out

    # ---------- lưu và nạp ----------

    def save(self, folder, tok, extra):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.encoder.config.save_pretrained(folder)
        tok.save_pretrained(folder)
        torch.save({k: v.to(torch.float16) if v.is_floating_point() else v for k, v in self.state_dict().items()}, folder / "model.pt")
        (folder / "generator.json").write_text(json.dumps(extra, indent=2, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, folder, device):
        folder = Path(folder)
        model = cls(str(folder), pretrained=False)
        model.load_state_dict(torch.load(folder / "model.pt", map_location="cpu", weights_only=True))
        return model.to(device).eval(), AutoTokenizer.from_pretrained(folder), json.loads((folder / "generator.json").read_text(encoding="utf-8"))


def load_tokenizer(base):
    """RoBERTa cần add_prefix_space khi đầu vào đã tách từ."""
    kind = AutoConfig.from_pretrained(base).model_type
    return AutoTokenizer.from_pretrained(base, **({"add_prefix_space": True} if kind in ("roberta", "xlm-roberta") else {}))


def to_device(batch, device):
    return {k: ({a: b.to(device) for a, b in v.items()} if k == "enc" else v.to(device) if torch.is_tensor(v) else v)
            for k, v in batch.items()}
