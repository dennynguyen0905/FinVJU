# AGENTS.md: hướng dẫn cho AI agent và người mới vào dự án

File này viết ngắn gọn cho người hoặc AI agent (Claude Code, Codex, Cursor...) chuẩn bị sửa code. Tổng quan đầy đủ nằm trong [README.md](README.md).

> **Đang làm dở: đọc [KE_HOACH.md](KE_HOACH.md) trước.** File đó ghi mục tiêu, quyết định đã chốt và tiến độ của phần hỏi đáp trên báo cáo tài chính. Làm xong bước nào thì cập nhật ngay vào đó.

## Dự án trong 5 dòng
- Có hai phần: **FiQA** (xếp hạng câu trả lời có sẵn, đã xong) và **FinQA** (hỏi đáp trên file báo cáo tài chính PDF, xem KE_HOACH.md). Bốn dòng dưới nói về phần FiQA.
- Bài toán: **re-ranking câu trả lời cho câu hỏi tài chính** trên dữ liệu FiQA 2018 Task 2.
- Pipeline: **BM25 lấy 50 ứng viên (tính sẵn) → BERT cross-encoder chấm lại điểm → xếp hạng**.
- Dự án bám theo 2 bài Towards Data Science về Jina + FinBERT-QA, nhưng **không dùng Jina**. Mã viết bằng PyTorch + HuggingFace Transformers thuần (Jina 1.x đã ngừng phát triển và không chạy trên Python 3.11).
- Metric: nDCG@10 (chính, dùng để chọn checkpoint), MRR@10, P@1, kèm Recall@50 làm giới hạn trên.
- Ngôn ngữ trong code và comment: **tiếng Việt** cho docstring và comment, tiếng Anh cho tên biến và hàm.

## Môi trường
- Windows 11, Python 3.11.9, môi trường ảo `.venv/` (torch 2.11 + CUDA 12.8, transformers 5.x).
- Chạy lệnh **từ thư mục gốc**: `python src/<script>.py ...`. Các module trong `src/` import lẫn nhau trực tiếp (`from data import ...`), không phải package, nên **không** chạy bằng `python -m src.xxx`.
- Kích hoạt: `.\.venv\Scripts\Activate.ps1`, hoặc gọi thẳng `.\.venv\Scripts\python.exe`.
- Không có test tự động. Để kiểm tra nhanh sau khi sửa, chạy:
  ```
  python src/train.py --model ProsusAI/finbert --name smoke --epochs 1 --limit 50
  python src/evaluate.py --baseline --split valid
  ```

## Bản đồ mã nguồn
| File | Vai trò | Hàm chính |
|---|---|---|
| `src/download_data.py` | Tải FiQA và FinQA vào `data/`, kiểm tra sha256 | `main()` |
| `src/data.py` | Nạp dữ liệu, tạo cặp huấn luyện | `load_texts()`, `load_split(split)`, `build_train_pairs(...)` |
| `src/metrics.py` | Metric xếp hạng của từng bài toán | `TASK_METRICS`, `evaluate_rankings(rankings, samples, task)` |
| `src/rerank.py` | Suy luận cross-encoder | `score_pairs(...)`, `rerank_samples(...)` → `dict qid -> [docid đã xếp]` |
| `src/train.py` | Fine-tune (`--data fiqa` hoặc `finqa`), mỗi lần chạy ghi vào một thư mục mới `runs/<run_id>/` | `train_model(args, run)`, `main()` |
| `src/tracking.py` | Ghi config, input, output, eval của từng lần train; sinh `runs/INDEX.md` | `Run`, `record_eval(...)`, `update_index()` |
| `src/evaluate.py` | Đánh giá, ghi `results/<name>_<split>.json`, thứ hạng từng câu vào `results/rankings/` và `eval.json` của run | `main()` |
| `src/retrieve.py` | BM25 trên toàn bộ 57.600 đoạn, dùng cho demo | `BM25Retriever.search(question, k)` |
| `src/finqa.py` | Đọc FinQA, đổi về dạng `[qid, [đúng], [ứng viên]]` | `as_ranking(split, scope)`, `row_to_text(...)` |
| `src/program.py` | Đọc và thực thi phép tính của FinQA (`subtract(a, b), divide(#0, b)`) | `parse(...)`, `execute(steps, table)`, `to_formula(...)` |
| `src/generator.py` | Model sinh phép tính: encoder BERT/RoBERTa + decoder LSTM trỏ vào số trong đầu vào | `ProgramGenerator`, `Collator` |
| `src/train_gen.py` | Train model sinh phép tính; cần thứ hạng dòng của model tìm dòng cho train và valid. Bị dừng thì chạy tiếp bằng `--resume <run_id>` | `train_model(args, run)` |
| `src/pdf_report.py` | PDF thành câu và dòng bảng, kèm số trang, vị trí, tên cột, mục cha; báo cáo tiếng Việt thì chuyển cho `pdf_vi.py` | `parse_pdf(path_hoặc_bytes, ocr=...)` |
| `src/ocr.py` | Đọc chữ trên trang ảnh quét, chạy trên máy này: PP-OCRv6 tìm khung và đọc số, PaddleOCR-VL đọc chữ tiếng Việt | `Ocr().segments(page)`, `split_numbers(...)` |
| `src/pdf_vi.py`, `src/vi_labels.json` | Dựng dòng bảng từ báo cáo tiếng Việt (cột mã số, thuyết minh, "Số đầu năm"); bảng từ để sửa dấu OCR đọc sai, sinh bằng `make_vi_native.py --labels` | `parse_pages(...)` |
| `src/vietnam.py` | Số, tên cột, tên chỉ tiêu theo mẫu báo cáo Việt Nam | `vn_number(...)`, `year_column(...)`, `clean_label(...)` |
| `src/translate_finqa.py` | Dịch FinQA sang tiếng Việt bằng MADLAD-400, ghi `data/finqa_vi/` | `Translator` |
| `src/make_vi_native.py` | Tự sinh câu hỏi trên báo cáo Việt Nam thật, ghi `data/vi_native/`; chia tập theo công ty | `split_companies(...)` |
| `src/train_translate.py` | Train model dịch câu hỏi Việt sang Anh, dùng khi hỏi tiếng Việt trên báo cáo tiếng Anh | `translate(...)`, `train_model(args, run)` |
| `src/check_multi.py` | Kiểm dữ liệu đa ngôn ngữ trước khi train; lỗi thì thoát mã 1 | (script) |
| `scripts/pipeline_vi.sh` | Cả quy trình Anh + Việt trên server GPU, chạy lại là làm tiếp từ bước dở | (script) |
| `src/report_qa.py` | Hỏi đáp trên một báo cáo PDF; chấm trên `tests/bao_cao_that.json`, hoặc `tests/bao_cao_viet.json` khi thêm `--set vi`, `--set mix` | `Report`, `find_lines(...)`, `compute(...)` |
| `src/demo.py`, `src/demo.html`, `src/demo_viewer.js` (khung xem PDF), `src/vendor/` (PDF.js, không sửa) | Giao diện demo hai chế độ, báo cáo PDF và FiQA (thư viện chuẩn, chỉ nghe 127.0.0.1); đang mở công khai ở https://finqa.dtree.dev, xem KE_HOACH.md; model lấy từ các run còn checkpoint | `Engine.ask(...)`, `Engine.ask_report(...)`, `list_models(task)` |
| `src/summarize.py` | Gộp `results/*_test.json` thành bảng và `comparison.png` | (script) |

## Quy ước dữ liệu (quan trọng)
- Mỗi mẫu split có dạng `[qid, [docid đúng...], [50 docid ứng viên]]`. Các ứng viên **đã theo thứ tự BM25**, và baseline chính là thứ tự này.
- `qid`/`docid` là int, **không liên tục**. Luôn tra qua `qid2text` / `docid2text`.
- Đáp án đúng có thể **không** nằm trong 50 ứng viên. Câu hỏi như vậy vẫn được tính điểm 0 khi đánh giá. **Không lọc bỏ các câu này**, nếu không kết quả sẽ không so được với FinBERT-QA.
- `data/raw/*.tsv` có cột đầu không tên (index của pandas). Đọc bằng `pd.read_csv(path, sep="\t", index_col=0)`.
- `data/` là dữ liệu gốc: **không ghi đè, không sửa**. Kết quả sinh ra chỉ ghi vào `runs/` và `results/`. `results/demo_history.jsonl` là câu hỏi người dùng nhập vào demo: không commit.

## Quy tắc bắt buộc
1. **Pickle phải nạp qua `data.load_pickle()`** (dùng `_SafeUnpickler`, chặn mọi class/hàm). Không dùng `pickle.load` trực tiếp với file tải từ internet. Nếu cần lưu cấu trúc phức tạp, dùng JSON, `torch.save` cho tensor, hoặc `save_pretrained`.
2. **Không dùng tập test để chọn mô hình hay siêu tham số.** Chọn trên `valid`, và chỉ báo cáo `test` một lần ở cuối. Áp dụng cho FiQA, FinQA và cả bộ câu hỏi trên báo cáo thật (`report_qa.py --split test`).
3. Giữ **giao diện chung** `rankings: dict[qid, list[docid]]` giữa retriever/re-ranker và `evaluate_rankings`. Một retriever hoặc ranker mới chỉ cần trả về đúng dạng này.
4. Đầu ra model: hỗ trợ cả head 1 logit (mặc định khi train) lẫn 2 logit (BERT phân loại cổ điển). Logic này nằm ở `rerank.score_pairs`.
5. **Mọi lần train phải được ghi lại** trong `runs/<YYYYMMDD-HHMMSS>_<tên>/`, kể cả lần lỗi:
   | File | Nội dung |
   |---|---|
   | `config.json` | lệnh chạy, siêu tham số (gồm seed), phiên bản thư viện, GPU, trạng thái |
   | `input.json` | model gốc + commit HF, file dữ liệu + sha256, số câu/cặp, một ví dụ đầu vào |
   | `output.json` | giữ epoch nào, vì sao, sha256 của checkpoint |
   | `eval.json` | điểm valid từng epoch, điểm do `evaluate.py` chấm |
   | `checkpoint/` | trọng số và tokenizer của epoch tốt nhất |

   - Chỉ train qua `src/train.py` và `src/train_gen.py`. Script train mới phải dùng lại `tracking.Run`, không tự chế cách ghi khác.
   - Không sửa tay, không ghi đè, không dùng lại thư mục của run cũ. Muốn đổi tham số thì chạy lần mới với `--name` nói rõ điểm khác, ví dụ `finbert-lr3e6`.
   - Chấm test bằng `python src/evaluate.py --model runs/<run_id>/checkpoint`, để điểm tự vào `eval.json` và `runs/INDEX.md`.
   - Run bị ngắt đột ngột (máy khởi động lại) vẫn ghi "đang chạy": đóng bằng `python src/tracking.py --close <run_id> --reason "..."`, không sửa tay, không dùng để so sánh.
   - Lần chạy có `--limit` là chạy **thử**: không đưa vào báo cáo, không so sánh với lần chạy đầy đủ.
   - Khi báo kết quả cho người dùng, luôn kèm `run_id`.
6. Không commit `.venv/`, `data/`, `runs/*/checkpoint/`; repo GitHub đang public nên cũng không commit khóa, mật khẩu hay dữ liệu riêng. Thêm file dữ liệu mới thì khai báo URL và sha256 trong `src/download_data.py`. Các file `.json` và `INDEX.md` trong `runs/` thì commit được.
7. **Sơ đồ phải khớp với code.** Đổi luồng dữ liệu, cách train, siêu tham số mặc định hoặc cách ghi run thì sửa `docs/diagrams/ve_so_do.py`, chạy lại nó, mở file `.png` để kiểm tra, rồi cập nhật [docs/SO_DO.md](docs/SO_DO.md). Không sửa tay file `.svg`/`.png`. Phong cách: nền trắng, khối phẳng; xanh dương = dữ liệu/bước xử lý, cam = bước mấu chốt, xanh lá = kết quả được giữ, khung xám = gom nhóm, nét đứt = vòng lặp hoặc ghi ngược.

## Việc tiếp theo (ưu tiên giảm dần)
1. (Xong 2026-12-25) Chạy baseline, train 3 backbone, chấm test, điền bảng kết quả vào README mục 5. Fine-tune trên FiQA chưa làm MiniLM tốt hơn bản zero-shot.
2. Phân tích lỗi từ `results/rankings/<name>_<split>.json` (không cần chấm lại): script in các câu hỏi bị xếp sai, so sánh thứ hạng trước và sau re-rank.
3. (Xong BM25: `src/retrieve.py`, Recall@50 trên valid 0,609) Thử thêm dense retriever để tăng Recall@50.
4. (Xong: `src/demo.py`) Demo câu hỏi → retriever → re-ranker → top-k, tương ứng query Flow trong bài Jina.
5. Đánh giá end-to-end (Precision@k, MRR) theo bài "Search engine evaluation in Jina": so sánh "chỉ retriever" với "retriever + ranker".

## Lưu ý kỹ thuật
- `ProsusAI/finbert` là FinBERT cho **sentiment**, với head 3 lớp. `train.py` tạo lại head với `num_labels=1`, nên sẽ có cảnh báo về trọng số head bị khởi tạo lại; đây là hành vi đúng. Checkpoint FinBERT-QA gốc của bài viết nằm trong repo FinBERT-QA, không có trên HF Hub.
- Nhiều đoạn trả lời dài hơn 256 token. Code dùng `truncation="only_second"` để chỉ cắt phần đoạn trả lời, không cắt câu hỏi.
- Thời gian chạy: valid/test mỗi câu hỏi chấm 50 cặp. Train full với `neg_per_pos=4` sinh ra khoảng 5 lần số cặp (q, đáp án đúng) mỗi epoch, nên cần GPU.
- `requirements.txt` chưa liệt kê `datasets` và `accelerate`, dù hai gói này đã cài trong `.venv` (code hiện chưa dùng). `rank_bm25` dùng trong `src/retrieve.py`.
