# Các lần train

File này do `src/tracking.py` tự sinh, **không sửa tay**. Lần chạy loại "thử" chỉ để kiểm tra code, không dùng để so sánh.

## FiQA: xếp hạng câu trả lời

Điểm ghi theo thứ tự nDCG@10 / MRR@10 / P@1.

| Run | Loại | Trạng thái | Model gốc | epoch · lr · batch · max_len · neg | Epoch tốt nhất | Valid | Test | Phút |
|---|---|---|---|---|---|---|---|---|
| *mốc BM25* | | | | | | 0.259 / 0.302 / 0.231 | 0.246 / 0.305 / 0.228 | |
| [20261225-133443_finbert-lr3e6](20261225-133443_finbert-lr3e6/) | đầy đủ | xong | ProsusAI/finbert | 5 · 3e-06 · 16 · 256 · 4 | 5 | 0.316 / 0.369 / 0.281 | 0.296 / 0.353 / 0.270 | 80.8 |
| [20261225-131356_msmarco-minilm](20261225-131356_msmarco-minilm/) | đầy đủ | xong | cross-encoder/ms-marco-MiniLM-L-12-v2 | 3 · 2e-05 · 16 · 256 · 4 | 3 | 0.343 / 0.397 / 0.303 | 0.321 / 0.387 / 0.321 | 20.5 |
| [20261225-122512_bert-base](20261225-122512_bert-base/) | đầy đủ | xong | bert-base-uncased | 3 · 2e-05 · 16 · 256 · 4 | 2 | 0.328 / 0.378 / 0.295 | 0.309 / 0.369 / 0.294 | 48.7 |
| [20261225-113634_finbert](20261225-113634_finbert/) | đầy đủ | xong | ProsusAI/finbert | 3 · 2e-05 · 16 · 256 · 4 | 1 | 0.326 / 0.377 / 0.292 | 0.303 / 0.359 / 0.276 | 48.5 |
| [20261225-113215_smoke](20261225-113215_smoke/) | thử (20 câu) | xong | ProsusAI/finbert | 1 · 2e-05 · 16 · 256 · 4 | 1 | 0.072 / 0.034 / 0.000 | – | 0.6 |

## FinQA: tìm dòng chứng cứ trong trang báo cáo

Điểm ghi theo thứ tự Recall@3 / Recall@5 / MRR@10.

| Run | Loại | Trạng thái | Model gốc | epoch · lr · batch · max_len · neg | Epoch tốt nhất | Valid | Test | Phút |
|---|---|---|---|---|---|---|---|---|
| *mốc BM25* | | | | | | 0.719 / 0.823 / 0.758 | – | |
| [20261226-013646_finqa-msmarco-minilm](20261226-013646_finqa-msmarco-minilm/) | đầy đủ | xong | cross-encoder/ms-marco-MiniLM-L-12-v2 | 3 · 2e-05 · 16 · 256 · 4 | 2 | 0.901 / 0.943 / 0.948 | – | 12.4 |
| [20261226-011335_finqa-bert-base](20261226-011335_finqa-bert-base/) | đầy đủ | xong | bert-base-uncased | 3 · 2e-05 · 16 · 256 · 4 | 3 | 0.901 / 0.942 / 0.947 | – | 23.1 |
| [20261226-001132_finqa-bert-base](20261226-001132_finqa-bert-base/) | đầy đủ | dừng giữa chừng | bert-base-uncased | 3 · 2e-05 · 16 · 256 · 4 | 1 | 0.885 / 0.937 / 0.934 | – | – |
| [20261225-234822_finqa-finbert](20261225-234822_finqa-finbert/) | đầy đủ | xong | ProsusAI/finbert | 3 · 2e-05 · 16 · 256 · 4 | 3 | 0.904 / 0.936 / 0.939 | – | 22.9 |
| [20261225-224811_finqa-finbert](20261225-224811_finqa-finbert/) | đầy đủ | dừng giữa chừng | ProsusAI/finbert | 3 · 2e-05 · 16 · 256 · 4 | 2 | 0.903 / 0.948 / 0.944 | – | – |

## FinQA: sinh phép tính ra đáp số

Điểm ghi theo thứ tự ExeAcc / ProgAcc.

| Run | Loại | Trạng thái | Model gốc | epoch · lr · batch · max_len · neg | Epoch tốt nhất | Valid | Test | Phút |
|---|---|---|---|---|---|---|---|---|
| [20261226-051314_gen-roberta-large](20261226-051314_gen-roberta-large/) | đầy đủ | xong | FacebookAI/roberta-large | 30 · 2e-05 · 16 · 512 · – | 25 | 0.677 / 0.643 | – | 46.6 |
| [20261226-033832_gen-roberta-large](20261226-033832_gen-roberta-large/) | đầy đủ | dừng giữa chừng | FacebookAI/roberta-large | 30 · 2e-05 · 16 · 512 · – | 1 | 0.478 / 0.448 | – | – |
| [20261226-032129_gen-roberta-large](20261226-032129_gen-roberta-large/) | đầy đủ | lỗi | FacebookAI/roberta-large | 30 · 2e-05 · 16 · 512 · – | 1 | 0.484 / 0.444 | – | 13.1 |
| [20261226-020427_gen-finbert](20261226-020427_gen-finbert/) | đầy đủ | xong | ProsusAI/finbert | 30 · 2e-05 · 16 · 512 · – | 29 | 0.576 / 0.552 | – | 76.9 |
| [20261226-020226_gen-smoke2](20261226-020226_gen-smoke2/) | thử (160 câu) | xong | ProsusAI/finbert | 2 · 2e-05 · 16 · 512 · – | 2 | 0.031 / 0.031 | – | 1.2 |
| [20261225-225104_gen-smoke](20261225-225104_gen-smoke/) | thử (320 câu) | xong | ProsusAI/finbert | 2 · 2e-05 · 16 · 512 · – | 2 | 0.062 / 0.047 | – | 1.7 |

## Dịch câu hỏi Việt sang Anh

Điểm ghi theo thứ tự WordF1.

| Run | Loại | Trạng thái | Model gốc | epoch · lr · batch · max_len · neg | Epoch tốt nhất | Valid | Test | Phút |
|---|---|---|---|---|---|---|---|---|
| [20261226-121027_vi-en](20261226-121027_vi-en/) | đầy đủ | xong | Helsinki-NLP/opus-mt-vi-en | 3 · 5e-05 · 32 · 112 · – | 3 | 0.846 | – | 8.7 |
| [20261226-120922_vi-en](20261226-120922_vi-en/) | đầy đủ | lỗi | Helsinki-NLP/opus-mt-vi-en | 3 · 5e-05 · 32 · 160 · – | – | – | – | 0.4 |
| [20261226-120821_vi-en](20261226-120821_vi-en/) | đầy đủ | dừng giữa chừng | Helsinki-NLP/opus-mt-vi-en | 3 · 5e-05 · 32 · 160 · – | – | – | – | – |
| [20261226-115937_vi-en](20261226-115937_vi-en/) | đầy đủ | dừng giữa chừng | Helsinki-NLP/opus-mt-vi-en | 3 · 5e-05 · 64 · 160 · – | 2 | 0.837 | – | – |
| [20261226-115910_vi-en-thu](20261226-115910_vi-en-thu/) | thử (200 câu) | xong | Helsinki-NLP/opus-mt-vi-en | 1 · 5e-05 · 64 · 160 · – | 1 | 0.621 | – | 0.2 |
| [20261226-115855_vi-en-thu](20261226-115855_vi-en-thu/) | thử (200 câu) | dừng giữa chừng | Helsinki-NLP/opus-mt-vi-en | 1 · 5e-05 · 64 · – · – | – | – | – | – |

## Tìm dòng, tiếng Anh và tiếng Việt (trung bình các bản ngôn ngữ, không so với bảng tiếng Anh)

Điểm ghi theo thứ tự Recall@3 / Recall@5 / MRR@10.

| Run | Loại | Trạng thái | Model gốc | epoch · lr · batch · max_len · neg | Epoch tốt nhất | Valid | Test | Phút |
|---|---|---|---|---|---|---|---|---|
| [20261226-072917_multi-finder](20261226-072917_multi-finder/) | đầy đủ | xong | BAAI/bge-reranker-v2-m3 | 3 · 1e-05 · 16 · 256 · 4 | 2 | 0.917 / 0.952 / 0.935 | – | 51.6 |
