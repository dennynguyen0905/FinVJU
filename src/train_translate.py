"""Train model dịch câu hỏi Việt -> Anh, để lọc BM25 khi hỏi tiếng Việt trên báo cáo tiếng Anh.

    python src/train_translate.py --name vi-en
    python src/train_translate.py --name vi-en-thu --limit 200 --epochs 1      # chạy thử

Dữ liệu: câu gốc tiếng Anh của FinQA và bản dịch tiếng Việt do src/translate_finqa.py tạo, đảo chiều (Việt là đầu vào, Anh gốc là đích),
thêm bảng thuật ngữ kế toán ở dưới. Chỉ dùng tập train; chọn epoch theo WordF1 trên câu hỏi valid: các từ có nghĩa của bản dịch trùng bao nhiêu với câu gốc.
"""
import argparse
import random
import re
import time
from collections import Counter

import torch
from torch.optim import AdamW
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, get_linear_schedule_with_warmup

from finqa import load_finqa
from retrieve import tokenize
from tracking import Run

BASE = "Helsinki-NLP/opus-mt-vi-en"
STOP = set("what was were is are the of in a an to from for and by on at as did do does how much many it its be that this with year years s".split())
# Thuật ngữ của báo cáo tài chính Việt Nam và cách báo cáo Mỹ gọi (nhiều cách thì cách nhau bằng "|")
TERMS = {
    "doanh thu thuần": "net sales|net revenue", "tổng doanh thu thuần": "total net sales|total net revenue", "doanh thu": "revenue|revenues",
    "tổng doanh thu": "total revenues|total revenue", "doanh thu dịch vụ": "service revenue|services net sales", "doanh thu bán hàng": "sales revenue|net sales", "các khoản giảm trừ doanh thu": "sales deductions",
    "giá vốn hàng bán": "cost of sales|cost of goods sold", "lợi nhuận gộp": "gross profit|gross margin", "biên lợi nhuận gộp": "gross margin percentage", "biên lợi nhuận ròng": "net profit margin",
    "lợi nhuận ròng": "net income|net earnings", "lợi nhuận sau thuế": "net income|profit after tax", "lợi nhuận trước thuế": "income before income taxes|earnings before income taxes",
    "lợi nhuận từ hoạt động kinh doanh": "operating income|income from operations", "chi phí hoạt động": "operating expenses", "tổng chi phí": "total costs and expenses|total expenses",
    "chi phí bán hàng": "selling expenses", "chi phí quản lý doanh nghiệp": "general and administrative expenses", "chi phí nghiên cứu và phát triển": "research and development expense",
    "chi phí thuế thu nhập": "income tax expense|provision for income taxes", "chi phí lãi vay": "interest expense", "thu nhập lãi": "interest income", "chi phí khấu hao": "depreciation expense",
    "khấu hao và phân bổ": "depreciation and amortization", "thu nhập khác": "other income", "lãi cơ bản trên cổ phiếu": "basic earnings per share", "lãi suy giảm trên cổ phiếu": "diluted earnings per share",
    "lợi nhuận trên mỗi cổ phiếu": "earnings per share", "cổ tức": "dividends", "cổ tức trên mỗi cổ phiếu": "dividends per share", "tổng tài sản": "total assets",
    "tài sản ngắn hạn": "current assets", "tài sản dài hạn": "non-current assets", "tổng tài sản ngắn hạn": "total current assets", "tiền và các khoản tương đương tiền": "cash and cash equivalents",
    "tiền mặt": "cash", "các khoản phải thu": "accounts receivable", "phải thu khách hàng": "trade receivables", "hàng tồn kho": "inventories", "chi phí trả trước": "prepaid expenses",
    "tài sản cố định hữu hình": "property , plant and equipment", "tài sản cố định vô hình": "intangible assets", "lợi thế thương mại": "goodwill", "đầu tư tài chính ngắn hạn": "short-term investments|marketable securities",
    "đầu tư vào công ty liên kết": "investments in affiliates|equity method investments", "nợ phải trả": "liabilities", "tổng nợ phải trả": "total liabilities", "nợ ngắn hạn": "current liabilities",
    "tổng nợ ngắn hạn": "total current liabilities", "nợ dài hạn": "long-term debt|non-current liabilities", "vay ngắn hạn": "short-term borrowings", "vay dài hạn": "long-term borrowings",
    "phải trả người bán": "accounts payable", "chi phí phải trả": "accrued expenses", "doanh thu chưa thực hiện": "deferred revenue", "thuế thu nhập hoãn lại": "deferred income taxes",
    "vốn chủ sở hữu": "shareholders equity|stockholders equity", "tổng nguồn vốn": "total liabilities and shareholders equity", "vốn cổ phần": "share capital", "lợi nhuận sau thuế chưa phân phối": "retained earnings",
    "lợi ích cổ đông không kiểm soát": "noncontrolling interests", "cổ phiếu quỹ": "treasury stock", "cổ phiếu phổ thông": "common stock", "mua lại cổ phiếu": "repurchases of common stock|share repurchases",
    "dòng tiền từ hoạt động kinh doanh": "cash flows from operating activities|net cash provided by operating activities", "dòng tiền từ hoạt động đầu tư": "cash flows from investing activities",
    "dòng tiền từ hoạt động tài chính": "cash flows from financing activities", "chi đầu tư tài sản cố định": "capital expenditures", "phí bảo hiểm": "insurance premiums", "phí bảo hiểm được hưởng": "premiums earned",
    "bồi thường bảo hiểm": "insurance losses and claims", "tiền gửi khách hàng": "customer deposits", "dư nợ cho vay": "loans outstanding", "dự phòng rủi ro tín dụng": "allowance for credit losses",
    "nợ gốc": "principal amount", "trái phiếu": "bonds|notes", "nợ thuê tài chính": "finance lease liabilities", "nghĩa vụ thuê hoạt động": "operating lease obligations", "nhân viên": "employees",
    "hệ số thanh toán hiện hành": "current ratio", "hệ số nợ trên vốn chủ sở hữu": "debt to equity ratio", "tỷ suất lợi nhuận trên tài sản": "return on assets", "tỷ suất lợi nhuận trên vốn chủ sở hữu": "return on equity",
}
ASKS = [("{v} năm {y} là bao nhiêu ?", "what was the {e} in {y} ?"), ("{v} thay đổi bao nhiêu phần trăm từ năm {x} đến năm {y} ?", "what was the percentage change in {e} from {x} to {y} ?"),
        ("{v} năm {y} tăng bao nhiêu so với năm {x} ?", "what was the increase in {e} from {x} to {y} ?"), ("{v} chiếm bao nhiêu phần trăm {v2} năm {y} ?", "what percentage of {e2} was {e} in {y} ?"),
        ("tỷ lệ {v} trên {v2} năm {y} ?", "what was the ratio of {e} to {e2} in {y} ?"), ("tổng {v} trong năm {x} và {y} ?", "what was the total {e} in {x} and {y} ?")]


def pairs_of(split):
    """[(Việt, Anh, có phải câu hỏi)] của một tập, bỏ câu trùng, câu giữ nguyên tiếng Anh và câu dài hơn hẳn một câu hỏi."""
    out = {}
    for en, vi in zip(load_finqa(split), load_finqa(split, "vi")):
        assert en["id"] == vi["id"].removeprefix("vi:")
        for a, b, ask in [(vi["qa"]["question"], en["qa"]["question"], True), *((v, e, False) for rv, re_ in zip(vi["table"], en["table"]) for v, e in zip(rv, re_)),
                          *((v, e, False) for k in ("pre_text", "post_text") for v, e in zip(vi[k], en[k]))]:
            if a != b and max(len(a), len(b)) <= 240 and re.search(r"[a-z]{2}", b):
                out.setdefault((a, b), ask)
    return [(a, b, ask) for (a, b), ask in out.items()]


def term_pairs(rng, n):
    keys, out = list(TERMS), []
    for _ in range(n):
        v, v2 = rng.sample(keys, 2)
        y = rng.randint(2006, 2026)
        fill = {"v": v, "v2": v2, "e": rng.choice(TERMS[v].split("|")), "e2": rng.choice(TERMS[v2].split("|")), "y": y, "x": y - 1}
        a, b = rng.choice(ASKS)
        out.append((a.format(**fill), b.format(**fill)))
    return out


def word_f1(guess, gold):
    a, b = (Counter(w for w in tokenize(s) if w not in STOP) for s in (guess, gold))
    same = sum((a & b).values())
    return 2 * same / max(1, sum(a.values()) + sum(b.values()))


@torch.inference_mode()
def translate(model, tok, texts, device, beams=4, batch=64):
    order, out = sorted(range(len(texts)), key=lambda i: len(texts[i])), [""] * len(texts)
    for i in range(0, len(order), batch):
        part = order[i:i + batch]
        enc = tok([texts[j] for j in part], return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        for j, s in zip(part, tok.batch_decode(model.generate(**enc, num_beams=beams, max_length=128), skip_special_tokens=True)):
            out[j] = s
    return out


def train_model(args, run):
    device, rng = torch.device("cuda" if torch.cuda.is_available() else "cpu"), random.Random(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda" and args.gpu_gb:                       # trên Windows, bộ đệm GPU cũng tính vào bộ nhớ của máy
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_gb * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    data, valid = pairs_of("train"), [(a, b) for a, b, ask in pairs_of("valid") if ask]
    asks, rest = [(a, b) for a, b, ask in data if ask], [(a, b) for a, b, ask in data if not ask]
    if args.limit:
        asks, rest, valid = asks[:args.limit], rest[:args.limit], valid[:args.limit]
    tok, model = AutoTokenizer.from_pretrained(args.model), AutoModelForSeq2SeqLM.from_pretrained(args.model, dtype=torch.float32).to(device)
    epoch_data = lambda: asks * args.ask_weight + rest + term_pairs(rng, args.terms)
    n = len(epoch_data())
    run.log_custom_input(args.model, [], {"n_train_questions": len(asks), "n_train_other": len(rest), "n_terms": args.terms, "n_valid_questions": len(valid), "n_train_pairs_per_epoch": n,
                                          "format": "câu tiếng Việt -> câu tiếng Anh", "example": {"vi": asks[0][0], "en": asks[0][1]}})
    score = lambda: sum(word_f1(g, e) for g, (_, e) in zip(translate(model.eval(), tok, [a for a, _ in valid], device), valid)) / len(valid)
    print(f"{len(asks)} câu hỏi, {len(rest)} câu khác, valid {len(valid)} câu; chưa train: WordF1 {score():.4f}", flush=True)
    opt = AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    steps = args.epochs * (n // args.batch_size)
    sched = get_linear_schedule_with_warmup(opt, int(0.05 * steps), steps)
    best = -1
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, items = time.time(), epoch_data()
        rng.shuffle(items)
        items = [b for i in range(0, len(items), 50 * args.batch_size) for b in sorted(items[i:i + 50 * args.batch_size], key=lambda p: len(p[0]))]      # câu dài gần nhau vào một batch
        batches = [items[i:i + args.batch_size] for i in range(0, len(items) - args.batch_size + 1, args.batch_size)]
        rng.shuffle(batches)
        total = 0.0
        for b in batches:
            enc = tok([a for a, _ in b], text_target=[e for _, e in b], return_tensors="pt", padding=True, truncation=True, max_length=args.max_len).to(device)
            enc["labels"][enc["labels"] == tok.pad_token_id] = -100
            with torch.autocast(device.type, dtype=torch.bfloat16):
                loss = model(**enc).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            total += loss.item()
        f1 = score()
        run.log_epoch({"epoch": epoch, "train_loss": total / len(batches), "time_s": time.time() - t0, "valid_WordF1": f1})
        print(f"epoch {epoch}: loss {total / len(batches):.4f}, valid WordF1 {f1:.4f}, {time.time() - t0:.0f} s", flush=True)
        if f1 > best:
            best = f1
            model.save_pretrained(run.checkpoint)
            tok.save_pretrained(run.checkpoint)
            run.log_best(epoch, f1, "WordF1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default=BASE)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--batch_size", type=int, default=32, help="64 làm máy 16 GB VRAM, 32 GB RAM hết bộ nhớ")
    ap.add_argument("--gpu_gb", type=float, default=5, help="trần bộ nhớ GPU, 0 = không giới hạn")
    ap.add_argument("--max_len", type=int, default=112)
    ap.add_argument("--ask_weight", type=int, default=2, help="mỗi epoch lặp lại các câu hỏi mấy lần")
    ap.add_argument("--terms", type=int, default=4000, help="số câu ghép từ bảng thuật ngữ mỗi epoch")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    run = Run(args.name, {"data": "vi-en", **vars(args)})
    print("ghi vào", run.dir)
    run.guard(lambda: train_model(args, run))


if __name__ == "__main__":
    main()
