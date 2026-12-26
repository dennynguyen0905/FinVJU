# Sơ đồ dự án

Hình 1 đến 5 nói về phần FiQA (chọn câu trả lời có sẵn), hình 6 và 7 về phần hỏi đáp trên báo cáo tài chính. Đọc lần lượt là hiểu dự án làm gì, không cần đọc code. Các hình do `docs/diagrams/ve_so_do.py` vẽ ra; bản `.svg` cùng tên phóng to không vỡ.

**Cách đọc màu:** xanh dương là dữ liệu hoặc bước xử lý, cam là bước mấu chốt, xanh lá là kết quả được giữ lại, khung xám gom các bước cùng nhóm, nét đứt là vòng lặp hoặc ghi ngược. Riêng hình 4, mỗi màu là một model.

## 1. Tổng quan
BM25 tìm nhanh 50 đoạn có từ khóa giống câu hỏi. FinBERT đọc kỹ từng đoạn và chấm điểm, rồi hệ thống giữ 10 đoạn điểm cao nhất. Hệ thống **chọn** đoạn có sẵn, không tự viết câu trả lời. Giao diện demo (`python src/demo.py`) chạy đúng luồng này, nhưng cho chọn model, số đoạn BM25 và số câu trả lời.

![Tổng quan](diagrams/01-tong-quan.png)

## 2. Luồng dữ liệu
Dữ liệu chia làm ba phần không dùng lẫn nhau: train để học, valid để chọn model, test để báo cáo. Nếu đáp án đúng không nằm trong 50 ứng viên thì FinBERT không thể tìm ra, nên khoảng 61% là mức trần của P@1 và MRR@10 trên test.

![Luồng dữ liệu](diagrams/02-luong-du-lieu.png)

## 3. Huấn luyện
Model chấm điểm 16 cặp một lúc, so với nhãn đúng/sai rồi chỉnh trọng số. Hết mỗi epoch, model làm bài trên tập valid; chỉ epoch có nDCG@10 cao nhất được giữ lại.

![Huấn luyện](diagrams/03-huan-luyen.png)

## 4. So sánh các model
Ba model xếp hạng lại cùng một danh sách ứng viên nên điểm so sánh được với nhau và với mốc BM25.

![So sánh model](diagrams/04-so-sanh-model.png)

## 5. Ghi lại mỗi lần train
Mỗi lần chạy có một thư mục riêng, không ghi đè lần cũ. Bảng tổng hợp nằm ở `runs/INDEX.md`. Quy tắc đầy đủ: [AGENTS.md](../AGENTS.md), mục "Quy tắc bắt buộc".

![Ghi lại lần train](diagrams/05-ghi-lai-lan-train.png)

## 6. Hỏi đáp trên báo cáo tài chính
Gửi file PDF, hệ thống tách thành từng câu và từng dòng bảng, tìm vài dòng cần cho câu hỏi, rồi chọn số và phép tính để ra đáp số. Dòng trích dẫn kèm số trang luôn hiện để người đọc kiểm tra lại, vì model có thể chọn nhầm số.

![Hỏi đáp trên báo cáo](diagrams/06-hoi-dap-bao-cao.png)

## 7. Train hai model của phần báo cáo
Cả hai học từ FinQA, bộ câu hỏi trên trang báo cáo thật có sẵn dòng chứng cứ và phép tính đúng. Model tìm dòng phải xong trước vì các dòng nó tìm được là đầu vào của model sinh phép tính.

![Train phần báo cáo](diagrams/07-huan-luyen-finqa.png)

## 8. Phần tiếng Việt
Không có bộ câu hỏi tiếng Việt nào giống FinQA, nên dữ liệu train được tạo bằng hai cách: dịch FinQA, và tự sinh câu hỏi từ bảng của báo cáo Việt Nam thật. Báo cáo kiểm toán ở Việt Nam phần lớn là ảnh quét, nên lúc trả lời phải đọc chữ trước.

![Phần tiếng Việt](diagrams/08-tieng-viet.png)
