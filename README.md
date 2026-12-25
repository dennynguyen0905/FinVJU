# Hỏi đáp tài chính (FiQA): BM25 + BERT re-ranking

Đây là hệ thống **tìm câu trả lời cho câu hỏi tài chính**. Khi có một câu hỏi (ví dụ *"Can I deduct my home office?"*), hệ thống tìm trong khoảng 57 nghìn đoạn trả lời có sẵn và đưa các đoạn phù hợp nhất lên đầu.

Dự án làm theo hai bài viết của Bithiah Yuan trên Towards Data Science:

1. [How to build a production-ready Financial Question Answering system with Jina and BERT](https://towardsdatascience.com/how-to-build-a-production-ready-financial-question-answering-system-with-jina-and-bert-48335103043f/): dựng hệ thống tìm kiếm hai tầng (truy hồi rồi xếp hạng lại) bằng một BERT đã fine-tune cho tài chính (FinBERT-QA).
2. [Search engine evaluation in Jina](https://towardsdatascience.com/search-engine-evaluation-in-jina-856616eb7f6f/): đo chất lượng hệ thống bằng các metric xếp hạng như Precision và MRR, so sánh **có** và **không có** bước re-rank bằng BERT.

Cả hai bài dựa trên dự án gốc [FinBERT-QA](https://github.com/yuanbit/FinBERT-QA).

> **Khác biệt so với bài viết:** bài viết dùng framework **Jina 1.x** (Flow, Executor, Driver, file YAML). Bản Jina đó đã ngừng phát triển, không chạy được trên Python 3.11 và API mới (Jina 3+/DocArray) khác hẳn. Dự án này giữ nguyên **phần học máy** (dữ liệu, mô hình, metric) và viết lại bằng **PyTorch + HuggingFace Transformers thuần**. Phần "hạ tầng phục vụ" của Jina (Flow, REST gateway, đánh chỉ mục) chưa có trong dự án; xem [Lộ trình](#6-lộ-trình--việc-cần-làm).

---

## 1. Bài toán

| | |
|---|---|
| **Loại bài toán** | Answer selection / passage re-ranking (một dạng Information Retrieval) |
| **Đầu vào** | Một câu hỏi tài chính bằng tiếng Anh, viết tự do |
| **Đầu ra** | Danh sách đoạn trả lời, xếp theo mức độ liên quan giảm dần |
| **Dữ liệu** | FiQA 2018, Task 2 (Opinion-based QA over financial data) |
| **Metric chính** | nDCG@10, MRR@10, Precision@1 |

## 2. Kiến trúc và thuật toán

![Một câu hỏi đi qua hệ thống](docs/diagrams/01-tong-quan.png)

Sơ đồ luồng dữ liệu, huấn luyện, so sánh model và cách ghi lại các lần train: **[docs/SO_DO.md](docs/SO_DO.md)**.

Hệ thống có **hai tầng**, giống bài viết gốc:

```
                       ┌──────────────────────────────────────────┐
  Câu hỏi ───────────► │ TẦNG 1: Retriever (BM25)                 │
                       │ Lọc nhanh 57k đoạn → 50 ứng viên         │  ← rẻ, recall cao
                       └───────────────────┬──────────────────────┘
                                           │ top-50 answer_id
                       ┌───────────────────▼──────────────────────┐
                       │ TẦNG 2: Re-ranker (BERT cross-encoder)   │
                       │ Chấm điểm từng cặp (câu hỏi, đoạn)       │  ← đắt, precision cao
                       │ [CLS] question [SEP] passage [SEP] → s   │
                       └───────────────────┬──────────────────────┘
                                           │ sắp xếp theo s giảm dần
                                           ▼
                                Top-k câu trả lời
```

### Tầng 1: Retriever BM25
- BM25 là thuật toán xếp hạng theo từ khóa, dựa trên TF-IDF có chuẩn hóa theo độ dài văn bản.
- **Hiện tại dự án dùng sẵn 50 ứng viên** mà FinBERT-QA đã tính trước (trong `data/pickle/*_set_50.pickle`). Vì vậy chưa cần chạy BM25.
- Hạn chế: nếu đáp án đúng không nằm trong 50 ứng viên thì tầng 2 không cứu được. Tỉ lệ câu hỏi có đáp án đúng trong top-50 gọi là **Recall@50**, và đó là **giới hạn trên** của mọi metric. `evaluate.py` in ra con số này.

### Tầng 2: Re-ranker BERT (cross-encoder)
- Câu hỏi và đoạn trả lời được ghép thành **một chuỗi** rồi đưa vào BERT. Head phân loại trả về **1 logit**, chính là điểm liên quan.
- **Huấn luyện kiểu pointwise:** mỗi cặp (q, a) có nhãn 1 nếu đúng, 0 nếu sai. Hàm mất mát là `BCEWithLogitsLoss`.
- **Hard negatives:** với mỗi đáp án đúng, lấy ngẫu nhiên `neg_per_pos=4` đáp án sai **trong chính 50 ứng viên BM25**. Các đoạn này giống câu hỏi về từ ngữ nhưng không phải đáp án, nên khó phân biệt hơn đoạn ngẫu nhiên. Mỗi epoch lấy một bộ negatives mới.
- Các tham số mặc định: AdamW, lr 2e-5, warmup tuyến tính 10%, max_len 256, batch 16, 3 epoch, fp16 khi có GPU, gradient clipping 1.0.
- Sau mỗi epoch, đánh giá trên tập valid và giữ checkpoint có **nDCG@10 valid cao nhất**.
- Các backbone có thể thử:
  - `ProsusAI/finbert`: BERT tiền huấn luyện thêm trên văn bản tài chính. Lưu ý đây **không phải** checkpoint FinBERT-QA gốc của bài viết.
  - `bert-base-uncased`: baseline BERT thông thường.
  - `cross-encoder/ms-marco-MiniLM-L-12-v2`: đã huấn luyện sẵn cho passage ranking. Có thể dùng zero-shot hoặc fine-tune tiếp.

### Metric (xem `src/metrics.py`)
| Metric | Ý nghĩa |
|---|---|
| **nDCG@10** | Chất lượng toàn bộ top-10. Đáp án đúng càng nằm cao thì điểm càng lớn (chiết khấu theo log₂ vị trí) |
| **MRR@10** | Trung bình của 1/(vị trí đáp án đúng **đầu tiên**). Bằng 0 nếu không có đáp án đúng trong top-10 |
| **P@1** | Tỉ lệ câu hỏi có kết quả đứng đầu là đáp án đúng |

Bài viết về evaluation dùng `PrecisionEvaluator` và `ReciprocalRankEvaluator` của Jina. Hai evaluator đó tương ứng với P@k và MRR ở đây.

## 3. Dataset

### Nguồn
- **FiQA 2018** (Financial Opinion Mining and Question Answering, thử thách tại hội nghị WWW'18): https://sites.google.com/view/fiqa/
- Câu hỏi và trả lời lấy từ StackExchange chuyên mục *Personal Finance & Money*.
- Các file đã xử lý và chia train/valid/test được lấy từ repo **[FinBERT-QA](https://github.com/yuanbit/FinBERT-QA)** (thư mục `data/` và script tải dữ liệu của repo đó). Dữ liệu **không nằm trong git** vì nặng; tải bằng `python src/download_data.py`.

### Cấu trúc `data/`
```
data/
├── raw/                                   # TSV gốc của FiQA Task 2 (cột đầu là index của pandas)
│   ├── FiQA_train_doc_final.tsv           # docid, doc (đoạn trả lời), timestamp, khoảng 57k đoạn
│   ├── FiQA_train_question_final.tsv      # qid, question, timestamp
│   └── FiQA_train_question_doc_final.tsv  # qid ↔ docid (cặp câu hỏi–đáp án đúng)
├── id_to_text/
│   ├── qid_to_text.pickle                 # dict  qid   -> nội dung câu hỏi
│   └── docid_to_text.pickle               # dict  docid -> nội dung đoạn trả lời
└── pickle/
    ├── train_set_50.pickle                # list các mẫu [qid, [docid đúng], [50 docid ứng viên BM25]]
    ├── valid_set_50.pickle
    ├── test_set_50.pickle
    └── labels.pickle                      # nhãn qid -> docid đúng (từ FinBERT-QA)
```

Một số điểm cần biết:
- `docid` **không liên tục** (có id tới hàng trăm nghìn). Luôn tra qua dict, không dùng làm chỉ số mảng.
- Một câu hỏi có thể có **nhiều** đáp án đúng.
- Muốn đếm số câu hỏi mỗi tập: `python -c "import sys; sys.path.insert(0,'src'); from data import load_split as L; print({s: len(L(s)) for s in ['train','valid','test']})"`

## 4. Cấu trúc mã nguồn

```
src/
├── download_data.py  # tải FiQA và FinQA vào data/, kiểm tra sha256
├── data.py       # nạp pickle (an toàn) và tạo cặp huấn luyện có hard negatives
├── metrics.py    # nDCG@10, MRR@10, P@1
├── rerank.py     # chấm điểm cặp (q, a) theo batch, xếp hạng 50 ứng viên
├── train.py      # fine-tune cross-encoder, mỗi lần chạy ghi vào runs/<run_id>/
├── tracking.py   # ghi config, input, output, eval của từng lần train; sinh runs/INDEX.md
├── evaluate.py   # đánh giá baseline BM25 hoặc một model → results/<tên>_<split>.json
└── summarize.py  # gộp results/*_test.json thành bảng markdown và results/comparison.png
```

Thư mục được tạo ra khi chạy: `runs/` (mỗi lần train một thư mục, bảng tổng hợp ở `runs/INDEX.md`), `results/` (kết quả đánh giá).

## 5. Cài đặt và chạy

**Yêu cầu:** Python 3.11 và GPU NVIDIA (khuyến nghị; trên CPU vẫn chạy được nhưng rất chậm). Phiên bản thư viện được ghim trong `requirements.txt`.

```powershell
# 0) Mới clone về: tạo môi trường và tải dữ liệu (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt      # đã gồm torch bản GPU (CUDA 12.8)
python src/download_data.py          # khoảng 190 MB

# Các lần sau chỉ cần kích hoạt môi trường
.\.venv\Scripts\Activate.ps1

# 1) Baseline: giữ nguyên thứ tự của BM25
python src/evaluate.py --baseline

# 2) Chạy thử nhanh để kiểm tra pipeline (vài phút)
python src/train.py --model ProsusAI/finbert --name smoke --epochs 1 --limit 200

# 3) Fine-tune các backbone
python src/train.py --model ProsusAI/finbert --name finbert
python src/train.py --model bert-base-uncased --name bert-base
python src/train.py --model cross-encoder/ms-marco-MiniLM-L-12-v2 --name msmarco-minilm

# 4) Đánh giá trên test (lấy <run_id> trong runs/INDEX.md)
python src/evaluate.py --model runs/<run_id>/checkpoint
python src/evaluate.py --model cross-encoder/ms-marco-MiniLM-L-12-v2 --name zero-shot-msmarco

# 5) Bảng so sánh và biểu đồ
python src/summarize.py
```

Kết quả nên trình bày theo mẫu dưới đây (điền sau khi chạy):

| Model | nDCG@10 | MRR@10 | P@1 |
|---|---|---|---|
| BM25 baseline | | | |
| zero-shot MS MARCO MiniLM | | | |
| BERT-base fine-tuned | | | |
| FinBERT fine-tuned | | | |
| MS MARCO MiniLM fine-tuned | | | |

Để so với kết quả công bố của FinBERT-QA, xem bảng trong README của repo [FinBERT-QA](https://github.com/yuanbit/FinBERT-QA).

## 6. Lộ trình và việc cần làm

**Đã có**
- [x] Dữ liệu FiQA đã chia sẵn, kèm 50 ứng viên BM25
- [x] Huấn luyện cross-encoder pointwise với hard negatives
- [x] Đánh giá nDCG@10, MRR@10, P@1 và Recall@50
- [x] Script tổng hợp kết quả

**Cần làm (cốt lõi)**
- [ ] Chạy baseline và fine-tune ít nhất 2–3 backbone, điền bảng kết quả
- [ ] Phân tích lỗi: lấy ví dụ câu hỏi model trả lời sai, so sánh trước và sau khi re-rank

**Mở rộng (phần "production" của bài viết Jina)**
- [ ] **Tự truy hồi end-to-end**: dùng `rank_bm25` (đã có trong requirements) hoặc dense retrieval (sentence-transformers + FAISS) trên toàn bộ 57k đoạn, thay cho ứng viên tính sẵn
- [ ] **Demo tìm kiếm**: CLI hoặc API (FastAPI/Gradio) nhận câu hỏi và trả top-k, tương ứng với query Flow trong bài Jina
- [ ] **Đánh giá end-to-end** theo bài 2: Precision@k và MRR của toàn pipeline, so sánh "chỉ retriever" với "retriever + BERT ranker"
- [ ] Thử huấn luyện kiểu pairwise/listwise và tăng max_len (nhiều đoạn trả lời dài hơn 256 token)
- [ ] (Tuỳ chọn) Port sang Jina 3+/DocArray nếu muốn bám sát kiến trúc trong bài viết

## 7. Tài liệu tham khảo
- Bithiah Yuan. *How to build a production-ready Financial Question Answering system with Jina and BERT*. Towards Data Science.
- Bithiah Yuan. *Search engine evaluation in Jina*. Towards Data Science.
- FinBERT-QA: https://github.com/yuanbit/FinBERT-QA
- FiQA 2018: https://sites.google.com/view/fiqa/
- Nogueira & Cho (2019). *Passage Re-ranking with BERT*. arXiv:1901.04085
- Araci (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models*. arXiv:1908.10063
