# Kịch bản trình bày đồ án

## Mở đầu

Em xây dựng hệ thống phát hiện gian lận trên luồng giao dịch. Đề tài kiểm tra hai việc. Thứ nhất là mô hình phát hiện được bao nhiêu ca so với luật đơn giản. Thứ hai là Spark có tái hiện được kết quả offline khi nhận giao dịch từ Kafka và ghi dữ liệu sang hệ thống lưu trữ hay không.

## Dữ liệu và thí nghiệm

PaySim là dữ liệu giao dịch tiền di động mô phỏng. Fraud Ecommerce là bộ dữ liệu mua hàng trực tuyến. Bộ tự sinh có hai pha để kiểm thử tải và thay đổi hành vi. Các tập huấn luyện, validation và test được chia theo thời gian. Em chọn ngưỡng trên validation rồi giữ cố định khi đánh giá test.

Trên 43.550 giao dịch PaySim test, Random Forest chỉ dùng thông tin trước giao dịch đạt F1 99,87%. Luật rút hết số dư đạt 98,15%. Model phát hiện thêm 55 ca và phát một cảnh báo nhầm. Dấu hiệu rút cạn số dư quá rõ trong PaySim nên em trình bày đây là kết quả trên một kịch bản mô phỏng. Khi chỉ dùng số tiền và loại giao dịch, F1 giảm còn 35,39%.

Trên Fraud Ecommerce, luật tái sử dụng thiết bị đạt 27,79% F1. XGBoost đạt 27,60% và Random Forest đạt 26,45%. Trên tập tự sinh, Random Forest PaySim phát hiện 14/50 ca ở pha đầu và 0/261 ca ở pha sau.

## Trình diễn

Mở [Dashboard](http://localhost:8501) và vào **Trình diễn → Gửi giao dịch mẫu**. Chờ trạng thái **Đã xử lý** rồi bấm **Mở hồ sơ vừa gửi**. Bật **Hiện giải thích điểm Random Forest (SHAP)** rồi trình bày điểm nền, ngưỡng và các đặc trưng làm tăng hoặc giảm điểm. Random Forest quyết định cảnh báo khi có đủ đặc trưng. Autoencoder ghi một điểm song song để đối chiếu. Mở **Giao dịch liên quan** để xem giao dịch trước đó của tài khoản trong cùng nguồn.

Chọn kết luận và nhập ghi chú, sau đó bấm **Lưu kết luận → Mở hồ sơ vừa lưu** để xem lịch sử trong PostgreSQL. Trang **Theo dõi mô hình → Kết quả người duyệt** hiển thị kết luận mới nhất của từng cảnh báo trong bảy ngày gần đây.

Mở **Theo dõi mô hình → Thử nghiệm tự sinh hai pha** để chỉ ra Recall giảm từ 28% xuống 0%. Giải thích rằng phân bố điểm giúp đặt câu hỏi về thay đổi dữ liệu, còn đo Recall cần nhãn gian lận. Sau đó mở **Kết quả mô hình** để đối chiếu ba bộ dữ liệu.

Ở **Fraud Ecommerce → Thử nghiệm CatBoost**, so sánh hai cấu hình trước và sau khi thêm lịch sử thiết bị và IP. Với cùng 8.324 lượt duyệt mô phỏng, cấu hình gốc tìm được 596 ca, cấu hình mở rộng tìm được 506 ca. Luật tái sử dụng thiết bị vẫn có F1 cao nhất trên lần chia hiện tại. Trình bày đây là kết quả sàng lọc ứng viên trước khi đưa vào luồng Spark.

Dùng mã replay đã lưu để đối chiếu số liệu. Lượt Lakehouse kiểm chứng 6.000 giao dịch và 404 cảnh báo khớp giữa PostgreSQL và Delta Lake trên SeaweedFS. Lượt thử Airflow ghi hai phiên bản nguồn lên MLflow. Trong phép thử cập nhật Ecommerce, cùng một container Spark xử lý 60 dòng với phiên bản cũ và 60 dòng với phiên bản mới.

## Câu hỏi dự kiến

- **Vì sao F1 PaySim rất cao?** Luật rút hết số dư đã đạt 98,15% F1. Kết quả mô hình phản ánh một dấu hiệu mạnh trong dữ liệu mô phỏng.
- **Tại sao p95 thay đổi theo tải?** Phát dồn khiến giao dịch chờ trong Kafka và micro-batch. Chỉ số đo từ lúc phát đến lúc ghi PostgreSQL.
- **Hai kho có ghi nguyên tử cùng lúc không?** Hai bước lưu trữ có khóa hỗ trợ thử lại. Lỗi ghi làm Spark giữ checkpoint. Hai kho có thể lệch tạm thời trong lúc khôi phục.
- **MLflow lưu gì?** MLflow lưu tham số, chỉ số và tên phiên bản. Gói model được phát hành trên thư mục dùng chung; Spark đọc lại giữa các micro-batch.
- **SHAP giải thích điều gì?** SHAP phân bổ mức chênh giữa điểm nền và điểm Random Forest của giao dịch cho các đặc trưng. Dashboard đối chiếu kết quả với điểm đã ghi trước khi hiển thị.
- **Khi nào nên huấn luyện lại?** Xem dữ liệu, nhãn đối chứng và các lỗi mới của mô hình. Kết quả người duyệt chỉ phản ánh những cảnh báo họ đã kết luận. Ứng viên huấn luyện lại cần vượt phép đánh giá theo thời gian trước khi thay phiên bản đang chạy.

Xem [số liệu chi tiết và lệnh chạy lại](THUC_NGHIEM_3_DATASET.md).
