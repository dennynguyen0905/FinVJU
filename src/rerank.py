"""Chấm điểm (câu hỏi, đoạn trả lời) bằng cross-encoder và xếp hạng 50 ứng viên."""
import torch
from tqdm import tqdm


@torch.no_grad()
def score_pairs(model, tokenizer, questions, passages, device, max_len=256, batch_size=64):
    model.eval()
    scores = []
    for i in range(0, len(questions), batch_size):
        enc = tokenizer(
            questions[i : i + batch_size],
            passages[i : i + batch_size],
            truncation="only_second",
            max_length=max_len,
            padding=True,
            return_tensors="pt",
        ).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(**enc).logits
        # 1 logit -> điểm trực tiếp; 2 logit (BERT cổ điển) -> logit lớp "đúng" - logit lớp "sai"
        s = logits[:, 0] if logits.shape[-1] == 1 else logits[:, 1] - logits[:, 0]
        scores.extend(s.float().cpu().tolist())
    return scores


def rerank_samples(model, tokenizer, samples, qid2text, docid2text, device, max_len=256,
                   batch_size=64, desc="rerank"):
    """Trả về dict qid -> list answer_id sắp xếp theo điểm giảm dần."""
    rankings = {}
    for qid, _, cand_ids in tqdm(samples, desc=desc):
        q = qid2text[qid]
        scores = score_pairs(model, tokenizer, [q] * len(cand_ids), [docid2text[c] for c in cand_ids],
                             device, max_len, batch_size)
        order = sorted(range(len(cand_ids)), key=lambda i: -scores[i])
        rankings[qid] = [cand_ids[i] for i in order]
    return rankings
