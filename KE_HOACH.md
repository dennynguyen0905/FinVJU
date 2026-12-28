# Kế hoạch: hỏi đáp trên báo cáo tài chính

> **Agent đọc file này trước khi làm.** Đây là nơi duy nhất ghi mục tiêu, quyết định đã chốt và tiến độ.
> Làm xong bước nào thì đánh dấu `[x]`, ghi `run_id` và kết quả ngay tại bước đó. Không xoá phần đã ghi.

## Mục tiêu (người dùng chốt ngày 2026-12-25)

Gửi **một file báo cáo tài chính tiếng Anh (PDF)** của doanh nghiệp, hỏi, và nhận **câu trả lời kèm trang trích dẫn**.

- **Giai đoạn 1:** gửi PDF, hỏi, nhận đúng dòng chữ hoặc dòng bảng chứa thông tin, kèm số trang.
- **Giai đoạn 2:** tự tính ra đáp số (tăng trưởng, tỷ lệ, chênh lệch...), kèm công thức và các dòng đã dùng.

Người dùng đã đồng ý làm cả hai giai đoạn. **Chưa** đồng ý đẩy lên GitHub: phải hỏi trước khi commit và push.

## Luồng đích

```
PDF ─► tách câu và dòng bảng (kèm số trang) ─► BM25 lọc nhanh ─► model xếp hạng ─► vài dòng đúng nhất ─► model sinh phép tính ─► máy tính ra đáp số
       └──────────────────────── giai đoạn 1 ─────────────────────────────────┘ └────────── giai đoạn 2 ───────────┘
```

## Quyết định đã chốt

| Việc | Chọn | Vì sao |
|---|---|---|
| Dữ liệu | FinQA (`data/finqa/`, MIT): 6.251 / 883 / 1.147 câu train/dev/test | Câu hỏi trên báo cáo thật; ba phần không trùng báo cáo |
| Tìm dòng | Cross-encoder như FiQA. Ứng viên là mọi câu và mọi dòng bảng của trang | Dùng lại được code train và chấm |
| Chọn checkpoint tìm dòng | Recall@3 trên dev | Thước đo của bài báo FinQA |
| Dòng bảng thành câu | Mẫu câu của FinQA: `the <dòng> of <cột> is <ô> ;` | Khớp dữ liệu gốc, so được với bài báo |
| Tính đáp số | Encoder + decoder sinh chương trình (`subtract(a, b), divide(#0, b)`), rồi máy thực thi | Phép tính luôn đúng và kiểm tra lại được; model không tự bịa số |
| Encoder cho phần tính | RoBERTa-large là chính, FinBERT để so sánh | Bài báo: RoBERTa-large 61,24%, FinBERT 50,10% |
| Chọn checkpoint phần tính | Execution accuracy trên dev | Thước đo của bài báo |
| Test | Chỉ chấm một lần, sau khi đã chọn xong bằng dev | Quy tắc 2 trong AGENTS.md |

## Mốc so sánh (bài báo FinQA, arXiv 2109.00122, tập test)

- Tìm dòng, BERT-base: Recall@3 = 89,66%, Recall@5 = 93,63%.
- Tính đáp số (execution accuracy): FinBERT 50,10 · BERT-base 50,00 · RoBERTa-base 56,10 · RoBERTa-large 61,24 · chuyên gia 91,16.

## Tiến độ

### Giai đoạn 1: tìm đúng dòng
- [x] 1.1 `src/finqa.py`: đọc FinQA, đổi về dạng `[qid, [đúng], [ứng viên]]` như FiQA
- [x] 1.2 `train.py`, `evaluate.py`, `tracking.py` nhận `--data finqa`; thêm Recall@3, Recall@5
- [x] 1.3 Đo mốc trên dev (Recall@3 / Recall@5): BM25 0,719 / 0,823; MiniLM chưa train 0,753 / 0,843
- [x] 1.4 Train FinBERT, BERT-base, MiniLM; **chọn FinBERT** theo Recall@3 trên dev như đã định trước. Ba model gần như ngang nhau (chênh 0,003), nên không được viết là FinBERT "thắng rõ". Lần đầu (`20261225-224811_finqa-finbert`) bị ngắt ở epoch 3 vì máy khởi động lại lúc 23:10, không dùng để so sánh.
  - [x] FinBERT: `20261225-234822_finqa-finbert`, giữ epoch 3, dev Recall@3 0,904 / Recall@5 0,936 / MRR@10 0,939
  - [x] BERT-base: `20261226-011335_finqa-bert-base`, giữ epoch 3, dev Recall@3 0,901 / Recall@5 0,942 / MRR@10 0,947 (lần trước `20261226-001132_finqa-bert-base` bị dừng vì thiếu RAM, không dùng)
  - [x] MiniLM: `20261226-013646_finqa-msmarco-minilm`, giữ epoch 2, dev Recall@3 0,901 / Recall@5 0,943 / MRR@10 0,948; nhỏ và train nhanh nhất
- [ ] 1.5 Đo khi tìm trên cả báo cáo thật: `python src/report_qa.py --retriever ...`. Bộ câu hỏi tự soạn `tests/bao_cao_that.json`: 30 câu `valid` (Apple, Berkshire 2023) để chỉnh code; 20 câu `test` (Coca-Cola 2023) chỉ chấm một lần ở cuối bằng `--split test`, chưa ai xem kết quả tách dòng của file này. Đã làm: gộp thứ hạng model với BM25 (RRF, trọng số 1) và bỏ dòng lặp; số câu valid có đủ số cần thiết trong top 1 / 3 / 5: chỉ BM25 18 / 23 / 26, FinBERT 19 / 29 / 30, BERT-base 22 / 30 / 30, MiniLM 20 / 28 / 30 (trên 30 câu, bản đã train xong). `--scope report` của evaluate.py ít giá trị vì mỗi báo cáo trong FinQA chỉ có khoảng 1,6 trang
- [x] 1.6 `src/pdf_report.py` (dùng `pypdfium2`): PDF thành câu và dòng bảng, có số trang và vị trí. Đã đối chiếu bảng kết quả kinh doanh, cân đối, lưu chuyển tiền của Apple và Berkshire
- [x] 1.7 Demo: gửi PDF, hỏi, hiện dòng trích dẫn kèm số trang. Đã thử bằng trình duyệt ở 1440, 1024 và 390 px
- [x] 1.8 Thư viện tài liệu (người dùng yêu cầu ngày 2026-12-26): gửi nhiều file, lưu trong trình duyệt, tích chọn tối đa 5 tài liệu cho một câu hỏi, khung xem PDF bên cạnh có tô vàng dòng trích, tự bôi vàng, tìm kiếm, chép. Xem mục "Thư viện tài liệu"

### Giai đoạn 2: tính đáp số
- [x] 2.1 `src/program.py`: khớp 100% đáp số FinQA (8.281 câu) và khớp code chấm gốc; `same_program` khớp 3.532/3.532 cặp thử
- [x] 2.2 `src/generator.py`, `src/train_gen.py`; đã chạy thử với `--limit`
- [x] 2.3 Train FinBERT và RoBERTa-large (`gen-finbert`, `gen-roberta-large`, 30 epoch, dòng do FinBERT tìm); chọn theo ExeAcc trên dev. RoBERTa-large phải thêm `--accum 2`: batch 16 nguyên khối cần 14,7 GB VRAM, chia đôi còn 10,5 GB
  - FinBERT xong: `20261226-020427_gen-finbert`, dev ExeAcc 0,5764, ProgAcc 0,5515 (epoch 29). Mốc bài báo 50,10 là trên test, không so thẳng được
  - **Chọn RoBERTa-large: `20261226-051314_gen-roberta-large`**, dev ExeAcc 0,6772, ProgAcc 0,6433 (epoch 25), train 47 phút trên server phòng lab. Bài báo 61,24 là trên test, không so thẳng được
  - Hai lần trước đó không dùng: `20261226-032129_gen-roberta-large` hỏng ở epoch 2 do lỗi code (không phải thiếu RAM), chỉ có epoch 1, **không dùng**. Chạy lại `20261226-033832_gen-roberta-large` thì bị Claude Code tự dừng lúc 03:49 vì cả máy gần hết bộ nhớ (chương trình khác chạy cùng lúc), mới xong epoch 1, **không dùng**. Máy này không đủ bộ nhớ (xin 15,3 GB) nên chuyển lên server
  - **Server GPU dùng chung của phòng lab** (người dùng đưa ngày 2026-12-26, cách kết nối hỏi người dùng, không ghi mật khẩu vào đây): thư mục `~/HaiD/finvju`, Python 3.11 và thư viện đúng phiên bản máy này. Quản trị gán cho tài khoản này card 1 (`/etc/profile.d/vlab-gpu-pin.sh`) nhưng card đó đầy; người dùng xác nhận ngày 2026-12-26 là được dùng card 0, nên đặt `FINVJU_GPU=0`. Muốn dùng card khác thì hỏi người dùng trước; không đụng tiến trình của người khác. `job.sh` chạy train; `wait.sh` chờ card trống 12 GB rồi tự train `gen-roberta-large`, tự chạy tiếp nếu hỏng, tự thôi sau 48 giờ (đã dùng để train `20261226-051314_gen-roberta-large`, xong lúc 05:59 ngày 2026-12-26, đã chép về và khớp sha256; môi trường còn để lại trên server). Xong thì chép `runs/<run_id>/` về đây (bỏ `resume.pt`) và sinh lại `runs/INDEX.md`
  - Từ 2026-12-26 04:00 `train_gen.py` lưu `runs/<run_id>/resume.pt` sau mỗi epoch; bị dừng thì chạy `python src/train_gen.py --resume <run_id> --name <tên>`. Đã thử: giết tiến trình giữa epoch 3 rồi chạy tiếp, loss khớp bản chạy liền. Hai run hỏng ở trên có trước chức năng này nên không tiếp tục được
  - Lỗi đã sửa trong `generator.py` (`allowed`): model được chọn phép tính trên dòng bảng khi đầu vào không có dòng bảng nào, chương trình bị cụt và phần chấm điểm bị vỡ. FinBERT train bằng luật cũ; chấm lại bằng luật mới điểm không đổi
- [ ] 2.4 (đã có cách làm: phép `value(x, none)` + câu hỏi tự sinh từ bảng, tham số `--lookup`; FinBERT đúng 97,5% câu tự sinh trên dev, nhưng chỉ 11/16 câu tra số trên báo cáo thật) Câu hỏi tra một con số ("doanh thu 2023 là bao nhiêu?"): FinQA hầu như không có, cần xử lý riêng
- [x] Đưa demo lên https://finqa.dtree.dev (người dùng yêu cầu ngày 2026-12-26), xem mục "Trang công khai"
- [x] 2.5 Demo: hiện đáp số, công thức và các dòng đã dùng. FinBERT (`20261226-020427_gen-finbert`) lên trang công khai lúc 04:00, RoBERTa-large lúc 06:05 ngày 2026-12-26 (đứng đầu, được chọn sẵn), đã thử bằng trình duyệt ở 1440 và 390 px

- [x] 2.6 Đáp số trên 30 câu `valid` của báo cáo thật (`report_qa.py --generator ...`): FinBERT đọc 3 dòng đúng 19/30 (tra số 11/16, tính 8/14), đọc 5 dòng đúng 14/30; RoBERTa-large đọc 3 dòng đúng 20/30 (tra số 11/16, tính 9/14), đọc 5 dòng đúng 19/30. Trên bộ nhỏ này hai model coi như ngang nhau. Demo mặc định đọc 3 dòng, đúng số dòng lúc train. Hay sai: lấy nhầm cột hoặc nhầm công ty con (Berkshire), câu tra số lại đi tính
- [x] 2.7 Cải thiện tách bảng PDF, truy hồi tỷ số tài chính và hậu kiểm đáp số:
  - `src/pdf_report.py`: gắn cờ `stmt` nhận diện BCTC hợp nhất, sửa `_header()` cho tiêu đề nhóm cột ngang nhiều tầng (như `Three Months Ended` vs `Twelve Months Ended`), kế thừa tên cột khi bảng tách khối, nhận diện tiêu đề mục GAAP không có dấu `:` và chặn gán nhầm dòng `Total ...` làm mục cha.
  - `src/report_qa.py`: bật `in_words_of()` cho câu hỏi tiếng Anh (thêm đồng nghĩa kế toán), thêm `decompose_question()` phân rã tỷ số tài chính ẩn (`current ratio`, `gross/operating/net margin`, `effective tax rate`, `debt-to-equity/assets`, `ROA`, `ROE`, `free cash flow`), ưu tiên nhẹ BCTC hợp nhất khi RRF & khử trùng lặp `same_figures`, bổ sung hậu kiểm `compute(beam=6)` (từ chối khi thiếu năm `missing_years`, lọc phép tính vô lý trên câu tra cứu/tự chia/tự nhân, ưu tiên cùng 1 dòng bảng khi tính biến động 1 chỉ tiêu, chuẩn hóa dấu ngoặc âm cho `free cash flow`).
  - `src/demo.py` & `src/demo.html`: hiển thị đơn vị tiền tệ cho báo cáo tiếng Anh (`_unit`), độ tin cậy (`confidence`) và thông báo từ chối khi thiếu năm (`abstained`). Kiểm thử tự động tại `tests/test_report_qa.py` (8 test chạy được; 3 test tích hợp cần 4 PDF năm 2024 ở `../fin_report`, chưa khai báo trong `download_data.py` nên đang bị bỏ qua).
  - Sửa sau khi merge (PR #1, 2026-12-28): (1) giữ demo đọc **3 dòng**, sơ đồ 6 sửa theo: đọc 5 dòng thì tiếng Anh chỉ đúng 20/30, đọc 3 dòng đúng 22/30, model tính được train với 3 dòng; (2) `CALC_HINT` thêm `percentage`, trước đó câu "What percentage of ..." bị coi là tra số; (3) các luật hậu kiểm dựa trên từ khoá tiếng Anh và năm ghi rõ (`missing_years`, `_is_pure_lookup`, ưu tiên cùng dòng, sửa dấu, dự phòng tra ô) chỉ áp khi câu hỏi và các dòng đều tiếng Anh (`english_only`): trước đó `--set vi` tụt từ 19 xuống 14/30 (tính 6/12 xuống 1/12), vì báo cáo Việt ghi "Số đầu năm" thay cho năm.
  - Đáp số đúng trên 30 câu `valid`, đọc 3 dòng, tìm dòng `20261226-072917_multi-finder`. Trước PR / sau khi sửa: `en` (tính `20261226-051314_gen-roberta-large`) 19 → **24**/30; `vi` (tính `20261226-130627_multi-gen`) 19 → **21**/30; `mix` (dịch `20261226-121027_vi-en`, tính `20261226-051314_gen-roberta-large`) 14 → **19**/30. Luật và bảng đồng nghĩa được soạn khi đã xem các câu này, nên điểm cao hơn thực tế; chưa chấm `test`.

### Giai đoạn 3: tiếng Việt (đang làm, ghi lúc 12:30 ngày 2026-12-26)

Mục tiêu: hỏi tiếng Việt trên báo cáo Anh, hỏi trên báo cáo tiếng Việt (kể cả bản quét ảnh).

- [ ] **Train trên server lab** (tmux `finvju`, thư mục `~/HaiD/finvju`, card 0): `scripts/pipeline_vi.sh`, bước nào xong có dấu trong `.stage/`, nhật ký ở `pipeline.log`. Đang ở bước `train-dap-so` (run `20261226-120728_multi-gen`, 20 epoch, khoảng 4,6 phút mỗi epoch), sau đó là `moc-chua-train`. Bị ngắt thì chạy lại đúng lệnh ghi ở đầu script, nó làm tiếp từ bước dở. Mã phiên và mật khẩu đổi theo từng block, phải hỏi người dùng, không ghi vào đây.
  - Lúc 13:16 ngày 2026-12-26 server từ chối mật khẩu cũ (hết block). Lần xem cuối 12:48: xong epoch 8/20, valid ExeAcc tốt nhất 0,683 ở epoch 6. Cần người dùng đưa dòng ssh và mật khẩu mới rồi mới kiểm tra được: xem `tmux ls`, `pipeline.log`; nếu tmux đã tắt thì chạy lại lệnh ở đầu `scripts/pipeline_vi.sh`, nó `--resume` run dở.
- [x] Model tìm dòng `20261226-072917_multi-finder` (BGE-M3, epoch 2), đã tải về. FinQA valid Recall@3: Anh 0,910; Việt 0,882; hỏi Việt trên báo cáo Anh 0,901; hỏi Anh trên báo cáo Việt 0,890; báo cáo Việt thật khoảng 0,996. Trên câu hỏi tự soạn cho báo cáo thật, đủ số trong top-3: hỏi Anh 29/30, Vinamilk 17/20, hỏi Việt trên báo cáo Mỹ 19/30 (phải đọc mọi dòng).
- [x] Model dịch câu hỏi Việt sang Anh `src/train_translate.py`: run `20261226-121027_vi-en`, train trên máy này, WordF1 valid 0,569 lên 0,846. Bản dịch được dùng cho cả bước tìm dòng lẫn bước tính, sau khi `in_words_of` (`src/report_qa.py`) đổi tên chỉ tiêu sang cách gọi của chính báo cáo đó ("net revenue" thành "net sales" với Apple). Trên 30 câu phát triển: (`report_qa.py --set mix`, model tìm dòng `20261226-072917_multi-finder`): đủ số trong top-1/3/5 là 0,57 / 0,73 / 0,90, đáp số đúng 17/30 khi tính bằng `20261226-051314_gen-roberta-large`; hỏi thẳng bằng tiếng Anh thì đúng 20/30. Bảng từ đồng nghĩa được soạn sau khi xem 30 câu này, nên điểm trên chúng cao hơn thực tế. Đã so với bản bị ngắt sau epoch 2 `20261226-115937_vi-en` (đủ số trong top-1/3/5 là 18/25/28, đúng 18/30; bản đang dùng 17/22/27, đúng 17/30): lệch 1 đến 3 câu trên 30 là chưa phân biệt được, nên giữ bản train đủ vì WordF1 trên 859 câu valid cao hơn (0,846 so với 0,837). Không có bước đổi tên thì bản đang dùng chỉ đúng 11/30, nên đừng bỏ `in_words_of`.
- [ ] Xong thì tải về `runs/*_multi-gen`, `results/`, kiểm sha256, tạo lại `runs/INDEX.md`.
- [x] Đọc bản quét: `src/ocr.py`; dựng dòng tiếng Việt: `src/pdf_vi.py`. Đã thử trên Vinamilk 2023 và Dabaco 2023.
- [x] `src/report_qa.py --set vi|mix`, câu hỏi ở `tests/bao_cao_viet.json`. Tập phát triển: 20 câu Vinamilk, 10 câu Dabaco, 30 câu Việt hỏi báo cáo Mỹ. **Tập test: 20 câu Hoà Phát 2023, chỉ chấm một lần sau khi đã chốt mọi model.** Chỉ BM25, `vi` (30 câu): đủ số trong top-1/3/5 là 0,50 / 0,87 / 0,90; thêm model tìm dòng `20261226-072917_multi-finder`: 0,70 / 0,90 / 0,97.
- [x] `src/demo.py` đã hỗ trợ tiếng Việt, đọc bản quét chạy nền. **Trang công khai chưa cập nhật**: `demo.html` và `demo_viewer.js` bản mới còn ở `data/demo_vi/`, chép vào `src/` cùng lúc với khởi động lại demo, sau khi có model `multi-*`.
- [ ] Chọn theo valid, chấm test một lần, cập nhật README, AGENTS, sơ đồ, `requirements.txt` (đã thêm torchvision, opencv-python-headless, sentencepiece). Sơ đồ 6 và 8 đã vẽ xong.

Dữ liệu tiếng Việt: ViFinQA (`HuuDong03uet/ViFinQA`, từ `tinixai/ocr_annual_financials`), CC BY-NC 4.0: ghi nguồn, không dùng thương mại, không commit.

### Kết thúc
- [ ] 3.1 Chấm test một lần cho các model đã chọn, điền bảng dưới
- [ ] 3.2 Cập nhật README, AGENTS.md, sơ đồ (`docs/diagrams/ve_so_do.py`), ảnh demo
- [ ] 3.3 Hỏi người dùng về việc commit và push

## Trang công khai: https://finqa.dtree.dev

- Chạy ngay trên máy này: `src/demo.py --no_browser --public_host finqa.dtree.dev` ở 127.0.0.1:7860, đi ra ngoài qua Cloudflare Tunnel riêng tên `finqa` (`5cf75af5-755f-4d1f-bcd6-f400be298f8b`). Tắt máy là trang ngừng.
- Cấu hình và log: `C:\Users\LinhHai\.cloudflared\finqa\` (`config.yml`, `demo.log`, `tunnel.log`; `finqa.json` là khoá bí mật, không chép vào repo).
- **Chưa tự bật sau khi khởi động lại máy.** Bật lại: chạy demo bằng lệnh trên, rồi `cloudflared tunnel --config C:\Users\LinhHai\.cloudflared\finqa\config.yml run`.
- Model mới train xong và mọi sửa đổi ở `src/demo.py`, `src/demo_viewer.js` chỉ có hiệu lực sau khi khởi động lại demo. Sửa `src/demo.html` thì có hiệu lực **ngay** trên trang công khai, nên hãy sửa và thử ở một bản riêng, cổng khác, rồi mới chép vào.
- Ai có link cũng vào được. Đã có: file và lịch sử riêng theo cookie, giới hạn 30 câu/phút và 15 file/phút mỗi địa chỉ mạng, file tối đa 60 MB và 500 trang, mỗi người tối đa 8 tài liệu và cả máy chủ 24 tài liệu trong bộ nhớ, tối đa 3 model trong bộ nhớ. Sửa phần này thì phải thử lại với hai người dùng khác nhau.

## Thư viện tài liệu (demo)

- **File gốc, danh sách và chỗ bôi vàng nằm trong trình duyệt** (IndexedDB `finqa`: `docs`, `files`, `marks`; khoá là sha256 của file). Trình duyệt không cho lưu thì dùng bộ nhớ tạm và báo cho người dùng.
- Máy chủ chỉ giữ chữ đã tách, theo cặp (mã người dùng, sha256), tự xoá sau 2 giờ. Khi không còn, `/api/ask_report` trả mã 409 kèm `missing`; trang tự gửi lại file rồi hỏi tiếp, người dùng không phải làm gì.
- Hỏi nhiều tài liệu là hỏi cùng một câu trên từng tài liệu, **mỗi tài liệu một đáp số riêng**. Chưa có phép tính trộn số giữa hai tài liệu, vì FinQA không có loại câu này để train.
- Khung xem `src/demo_viewer.js` dùng PDF.js 6.5.438 (Apache-2.0) chép sẵn ở `src/vendor/`, không tải từ mạng ngoài. Vị trí dòng trích lấy từ `box` của `pdf_report.py` (điểm PDF, gốc ở góc trên bên trái).

## Kết quả

*(điền khi có, luôn kèm `run_id`)*

## Bài học khi làm (đọc trước khi sửa)

- **Điểm FinQA cao chưa chắc tốt trên file thật.** FinBERT sau 1 epoch đạt Recall@3 0,888 trên FinQA nhưng trên báo cáo thật từng thua BM25, vì chỉ được train trong phạm vi một trang. Cách chữa đang dùng: gộp thứ hạng với BM25. Luôn chạy thêm `src/report_qa.py`.
- Tên dòng bảng phải kèm mục cha ("americas : net sales"), nếu không model không phân biệt được với tổng.
- Nhãn FinQA có chỗ ghi `text_-1` (câu cuối) và vài dòng chứng cứ chỉ có dấu câu: đừng lọc bỏ.
- `curl` trên máy này lỗi kiểm tra chứng chỉ; tải file bằng Python (`src/download_data.py`).
- 30 câu `valid` trên báo cáo thật là do agent tự soạn và được dùng để sửa code, nên là tập **phát triển**; không dùng làm kết quả cuối. Bộ 20 câu `test` cũng tự soạn và nhỏ, khi báo cáo phải nói rõ.

- Lần train bị ngắt (máy khởi động lại, thiếu bộ nhớ): đóng run dở bằng `python src/tracking.py --close <run_id> --reason "..."`. `train_gen.py` thì chạy tiếp bằng `--resume <run_id>`, mất tối đa một epoch; `train.py` chưa có chức năng này nên phải train lại từ đầu.
- RAM máy 32 GB hay bị các ứng dụng khác chiếm gần hết; thiếu RAM thì tiến trình nền bị dừng. Xem RAM trống trước khi train, và tắt demo khi train.
- Tên `roberta-large` trên Hugging Face tải bị lỗi 404; dùng `FacebookAI/roberta-large`.

- SentencePiece trên Windows không mở được file ở đường dẫn có dấu tiếng Việt (thư mục dự án có dấu): `load_translator` chép tokenizer sang thư mục tạm rồi mới đọc.

## Giới hạn đã biết

- FinQA cho sẵn đúng trang báo cáo; file thật dài hàng trăm trang nên tìm khó hơn. Phải đo riêng (bước 1.5), không lấy điểm FinQA để nói cho file thật.
- Đáp số tự tính sai khá nhiều kể cả với model tốt nhất, nên giao diện **luôn** hiện dòng trích dẫn để kiểm tra lại.
- PDF dạng ảnh quét không có chữ: chưa hỗ trợ, phải báo rõ cho người dùng.
- Chỉ tiếng Anh.
- File PDF người dùng gửi lên có thể là tài liệu riêng: không commit, không gửi sang dịch vụ khác. Qua trang công khai, file đi qua Cloudflare rồi vào bộ nhớ của demo, tự xoá sau 2 giờ không dùng.
