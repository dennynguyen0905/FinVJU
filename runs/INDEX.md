# Các lần train

File này do `src/tracking.py` tự sinh, **không sửa tay**. Điểm ghi theo thứ tự nDCG@10 / MRR@10 / P@1. Lần chạy loại "thử" chỉ để kiểm tra code, không dùng để so sánh.

| Run | Loại | Trạng thái | Model gốc | epoch · lr · batch · max_len · neg | Epoch tốt nhất | Valid | Test | Phút |
|---|---|---|---|---|---|---|---|---|
| *mốc BM25* | | | | | | 0.259 / 0.302 / 0.231 | 0.246 / 0.305 / 0.228 | |
| [20261225-113634_finbert](20261225-113634_finbert/) | đầy đủ | đang chạy | ProsusAI/finbert | 3 · 2e-05 · 16 · 256 · 4 | – | – | – | – |
| [20261225-113215_smoke](20261225-113215_smoke/) | thử (20 câu) | xong | ProsusAI/finbert | 1 · 2e-05 · 16 · 256 · 4 | 1 | 0.072 / 0.034 / 0.000 | – | 0.6 |
