# Hỏi đáp tài chính: xếp hạng câu trả lời (FiQA) và hỏi đáp trên báo cáo PDF (FinQA)

Dự án có hai phần:

- **Phần 1, FiQA** (mục 1 đến 5): tìm câu trả lời có sẵn cho câu hỏi tài chính.
- **Phần 2, báo cáo PDF** ([mục 6](#6-phần-2-hỏi-đáp-trên-báo-cáo-tài-chính-pdf)): đưa vào báo cáo tài chính của doanh nghiệp, hỏi bằng tiếng Việt hoặc tiếng Anh, nhận đáp số kèm công thức và dòng trích dẫn có số trang.

Phần 1 là hệ thống **tìm câu trả lời cho câu hỏi tài chính**. Khi có một câu hỏi (ví dụ *"Can I deduct my home office?"*), hệ thống tìm trong khoảng 57 nghìn đoạn trả lời có sẵn và đưa các đoạn phù hợp nhất lên đầu.

Dự án làm theo hai bài viết của Bithiah Yuan trên Towards Data Science:

1. [How to build a production-ready Financial Question Answering system with Jina and BERT](https://towardsdatascience.com/how-to-build-a-production-ready-financial-question-answering-system-with-jina-and-bert-48335103043f/): dựng hệ thống tìm kiếm hai tầng (truy hồi rồi xếp hạng lại) bằng một BERT đã fine-tune cho tài chính (FinBERT-QA).
2. [Search engine evaluation in Jina](https://towardsdatascience.com/search-engine-evaluation-in-jina-856616eb7f6f/): đo chất lượng hệ thống bằng các metric xếp hạng như Precision và MRR, so sánh **có** và **không có** bước re-rank bằng BERT.

Cả hai bài dựa trên dự án gốc [FinBERT-QA](https://github.com/yuanbit/FinBERT-QA).

> **Khác biệt so với bài viết:** bài viết dùng framework **Jina 1.x** (Flow, Executor, Driver, file YAML). Bản Jina đó đã ngừng phát triển, không chạy được trên Python 3.11 và API mới (Jina 3+/DocArray) khác hẳn. Dự án này giữ nguyên **phần học máy** (dữ liệu, mô hình, metric) và viết lại bằng **PyTorch + HuggingFace Transformers thuần**. Phần "hạ tầng phục vụ" của Jina (Flow, REST gateway, đánh chỉ mục) chưa có trong dự án; xem [Lộ trình](#7-lộ-trình-và-việc-cần-làm).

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
├── retrieve.py   # BM25 trên toàn bộ 57.600 đoạn, để hỏi được câu bất kỳ
├── demo.py       # giao diện demo trong trình duyệt (trang web ở demo.html)
└── summarize.py  # gộp results/*_test.json thành bảng markdown và results/comparison.png
```

Thư mục được tạo ra khi chạy: `runs/` (mỗi lần train một thư mục, bảng tổng hợp ở `runs/INDEX.md`), `results/` (kết quả đánh giá; thứ hạng từng câu ở `results/rankings/`).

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

# 6) Giao diện demo, tự mở http://127.0.0.1:7860 (Ctrl+C để dừng)
python src/demo.py
```

### Giao diện demo

![Giao diện demo](docs/demo.png)

- Chọn model, số đoạn BM25 lấy ra (10–200), số câu trả lời hiển thị (1–10) và số token model đọc (64–512). Run nào còn `checkpoint/` thì tự có trong danh sách; máy mới clone về chưa train thì chỉ có BM25 và MiniLM zero-shot.
- Câu trả lời là đoạn **trích nguyên văn** từ FiQA, model không tự viết. Câu hỏi phải bằng tiếng Anh.
- Câu hỏi có sẵn trong FiQA thì demo đánh dấu đáp án đúng. Nút "Lấy câu hỏi mẫu" lấy ngẫu nhiên từ tập test.
- Demo tự chạy BM25 trên cả 57.600 đoạn (`src/retrieve.py`, Recall@50 trên valid 0,609) thay vì dùng 50 ứng viên tính sẵn (0,648). Vì vậy thứ hạng trong demo có thể khác lúc chạy `evaluate.py`.
- Chế độ Báo cáo PDF: gửi một hay nhiều báo cáo tiếng Anh, tích chọn tài liệu muốn hỏi, mỗi tài liệu có kết quả riêng. Bấm "Mở trang" để xem PDF ngay bên cạnh, dòng trích được tô vàng; khung xem có tìm kiếm, bôi vàng và chép. File lưu trong trình duyệt của người dùng, không lưu trên máy chủ.
- Bản đang mở công khai: https://finqa.dtree.dev. Chạy `python src/demo.py` thì trang chỉ mở được trên máy đang chạy. Lịch sử hỏi đáp lưu ở `results/demo_history.jsonl` và không commit.

### Kết quả

Điểm ghi theo thứ tự nDCG@10 / MRR@10 / P@1. Valid có 631 câu, dùng để chọn model; test có 333 câu, chỉ chấm sau khi đã train xong tất cả. Mỗi model train một lần (seed 42).

| Model | Valid | Test | Run |
|---|---|---|---|
| BM25 (mốc) | 0.259 / 0.302 / 0.231 | 0.246 / 0.305 / 0.228 | – |
| FinBERT fine-tuned, lr 3e-6, 5 epoch | 0.316 / 0.369 / 0.281 | 0.296 / 0.353 / 0.270 | `20261225-133443_finbert-lr3e6` |
| FinBERT fine-tuned | 0.326 / 0.377 / 0.292 | 0.303 / 0.359 / 0.276 | `20261225-113634_finbert` |
| BERT-base fine-tuned | 0.328 / 0.378 / 0.295 | 0.309 / 0.369 / 0.294 | `20261225-122512_bert-base` |
| MS MARCO MiniLM fine-tuned | 0.343 / 0.397 / 0.303 | 0.321 / 0.387 / 0.321 | `20261225-131356_msmarco-minilm` |
| MS MARCO MiniLM zero-shot (không train trên FiQA) | 0.339 / 0.408 / 0.341 | 0.323 / 0.390 / 0.333 | – |

- Mọi model đều hơn BM25.
- MiniLM zero-shot ngang bản fine-tuned: phần lợi đến từ việc đã học xếp hạng trên MS MARCO, chưa phải từ bước fine-tune trên FiQA.
- FinBERT không hơn BERT-base: tiền huấn luyện trên văn bản tài chính chưa cho thấy lợi ích ở bài toán này.
- nDCG@10 ở đây **không so trực tiếp** được với luận văn FinBERT-QA vì công thức khác nhau; MRR@10 và P@1 thì so được.

Để so với kết quả công bố của FinBERT-QA, xem bảng trong README của repo [FinBERT-QA](https://github.com/yuanbit/FinBERT-QA).

## 6. Phần 2: hỏi đáp trên báo cáo tài chính (PDF)

![Hỏi đáp trên một báo cáo](docs/diagrams/06-hoi-dap-bao-cao.png)

1. **Tách báo cáo thành từng dòng** (`src/pdf_report.py`, `src/pdf_vi.py`): mỗi câu và mỗi dòng bảng là một ứng viên, kèm số trang, tên cột và mục cha. Trang là ảnh quét thì đọc chữ ngay trên máy (`src/ocr.py`), khoảng 6 giây một trang.
2. **Tìm đúng dòng**: BM25 giữ 200 dòng, cross-encoder chấm lại, rồi gộp hai thứ hạng.
3. **Tính đáp số** (`src/generator.py`): model chọn số trong các dòng tìm được và chọn phép tính, máy thực thi. Model không tự viết ra con số.

Model có thể chọn nhầm dòng hoặc nhầm số, nên giao diện luôn hiện dòng trích dẫn để người đọc kiểm tra lại.

### Tiếng Việt

![Phần tiếng Việt](docs/diagrams/08-tieng-viet.png)

- Hỏi tiếng Việt trên báo cáo tiếng Việt, kể cả bản quét: dùng model đa ngôn ngữ, train trên FinQA dịch sang tiếng Việt và câu hỏi tự sinh từ báo cáo thật.
- Hỏi tiếng Việt trên báo cáo tiếng Anh: dịch câu hỏi sang tiếng Anh bằng một model nhỏ đã train theo từ vựng kế toán, rồi tìm và tính như câu hỏi tiếng Anh.

### Dữ liệu của phần 2

| Bộ | Dùng để | Nguồn và giấy phép |
|---|---|---|
| FinQA | train, valid, test: 8.281 câu hỏi có dòng chứng cứ và phép tính | Chen và cộng sự, 2021, [arXiv:2109.00122](https://arxiv.org/abs/2109.00122) |
| FinQA tiếng Việt | train, valid, test | tự dịch từ FinQA bằng MADLAD-400 3B (`src/translate_finqa.py`) |
| Câu hỏi trên báo cáo Việt Nam | train, valid, test, chia theo công ty | tự sinh (`src/make_vi_native.py`) từ [ViFinQA](https://huggingface.co/datasets/HuuDong03uet/ViFinQA), văn bản gốc của TiniX AI. **CC BY-NC 4.0: chỉ dùng phi thương mại** |
| Câu hỏi trên file thật | đo chất lượng ngoài FinQA | tự soạn: `tests/bao_cao_that.json`, `tests/bao_cao_viet.json` |

Dữ liệu và trọng số model không nằm trong git.

### Chạy

```powershell
# Tìm dòng, tiếng Anh. Sau đó chấm sẵn thứ hạng dòng cho model tính
python src/train.py --data finqa --model ProsusAI/finbert --name finqa-finbert
python src/evaluate.py --data finqa --model runs/<run_id>/checkpoint --split train
python src/evaluate.py --data finqa --model runs/<run_id>/checkpoint --split valid

# Tính đáp số, tiếng Anh
python src/train_gen.py --model FacebookAI/roberta-large --retriever <run_id tìm dòng> --name gen-roberta-large

# Model dịch câu hỏi Việt sang Anh (cần data/finqa_vi/)
python src/train_translate.py --name vi-en

# Hỏi thử trên báo cáo thật: --set en, vi hoặc mix (hỏi Việt trên báo cáo Anh)
python src/report_qa.py --set mix --retriever runs/<run_id>/checkpoint --generator runs/<run_id>/checkpoint --translator runs/<run_id>/checkpoint
```

Bản đa ngôn ngữ cần GPU lớn: `scripts/pipeline_vi.sh` chạy trọn từ tải dữ liệu, dịch, sinh câu hỏi đến train hai model trên một server Linux, và làm tiếp được từ bước dở.

## 7. Lộ trình và việc cần làm

**Đã có**
- [x] Dữ liệu FiQA đã chia sẵn, kèm 50 ứng viên BM25
- [x] Huấn luyện cross-encoder pointwise với hard negatives
- [x] Đánh giá nDCG@10, MRR@10, P@1 và Recall@50
- [x] Script tổng hợp kết quả

**Cần làm (cốt lõi)**
- [x] Chạy baseline và fine-tune 3 backbone, điền bảng kết quả
- [ ] Phân tích lỗi (thứ hạng từng câu đã có trong `results/rankings/`): lấy ví dụ câu hỏi model trả lời sai, so sánh trước và sau khi re-rank

**Mở rộng (phần "production" của bài viết Jina)**
- [x] **Tự truy hồi bằng BM25** trên toàn bộ 57k đoạn (`src/retrieve.py`)
- [ ] **Dense retrieval** (sentence-transformers + FAISS) trên toàn bộ 57k đoạn, thay cho ứng viên tính sẵn
- [x] **Demo tìm kiếm** (`src/demo.py`): nhận câu hỏi và trả top-k, tương ứng với query Flow trong bài Jina
- [ ] **Đánh giá end-to-end** theo bài 2: Precision@k và MRR của toàn pipeline, so sánh "chỉ retriever" với "retriever + BERT ranker"
- [ ] Thử huấn luyện kiểu pairwise/listwise và tăng max_len (nhiều đoạn trả lời dài hơn 256 token)
- [ ] (Tuỳ chọn) Port sang Jina 3+/DocArray nếu muốn bám sát kiến trúc trong bài viết

## 8. Tài liệu tham khảo
- Bithiah Yuan. *How to build a production-ready Financial Question Answering system with Jina and BERT*. Towards Data Science.
- Bithiah Yuan. *Search engine evaluation in Jina*. Towards Data Science.
- FinBERT-QA: https://github.com/yuanbit/FinBERT-QA
- FiQA 2018: https://sites.google.com/view/fiqa/
- Chen và cộng sự (2021). *FinQA: A Dataset of Numerical Reasoning over Financial Data*. arXiv:2109.00122
- ViFinQA: https://huggingface.co/datasets/HuuDong03uet/ViFinQA (CC BY-NC 4.0)
- Nogueira & Cho (2019). *Passage Re-ranking with BERT*. arXiv:1901.04085
- Araci (2019). *FinBERT: Financial Sentiment Analysis with Pre-trained Language Models*. arXiv:1908.10063
