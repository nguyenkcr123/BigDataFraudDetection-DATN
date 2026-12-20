# Thực nghiệm phát hiện gian lận trên ba bộ dữ liệu

| Nguồn | Số dòng | Số nhãn gian lận | Mục đích |
| --- | ---: | ---: | --- |
| PaySim | 6.362.620 | 8.213 | So sánh mô hình với luật chuyển/rút tiền và kiểm tra suy luận streaming. |
| Fraud Ecommerce | 151.112 | 14.151 | Đánh giá độc lập trên giao dịch mua hàng trực tuyến. |
| Dữ liệu tự sinh | 50.000 | 311 | Đo tải và quan sát cảnh báo khi tỷ lệ và mẫu gian lận thay đổi. |

Nguồn công khai. [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) · [Fraud Ecommerce của Binh Vu](https://www.kaggle.com/datasets/vbinh002/fraud-ecommerce)

## Đánh giá offline

PaySim chỉ đưa `TRANSFER` và `CASH_OUT` vào phép so sánh. Train đến hết `step=480`, validation từ 481 đến 600 và test sau 600. Tập test có 43.550 giao dịch, gồm 1.600 ca gian lận. Dữ liệu huấn luyện dùng toàn bộ 5.349 ca gian lận trong khoảng train và 120.000 giao dịch bình thường được lấy mẫu bằng seed 42.

Fraud Ecommerce chia theo thời điểm đặt mua, xấp xỉ 70% train, 15% validation và 15% test. Tập test sau `2015-09-14 02:11:33` có 22.667 giao dịch, gồm 1.034 ca gian lận. Đặc trưng thiết bị đếm các giao dịch có thời điểm sớm hơn giao dịch hiện tại, gồm cả lịch sử trước mốc bắt đầu replay.

Bộ tiền xử lý được fit trên tập train. Autoencoder học tái tạo các giao dịch bình thường. Ngưỡng của mô hình tối đa hóa F1 trên validation. Các chỉ số dưới đây đo riêng lớp gian lận trên test. AP là Average Precision. Luật nhị phân chỉ có một điểm vận hành.

| Nguồn | Phương pháp | Precision | Recall | F1 | AP |
| --- | --- | ---: | ---: | ---: | ---: |
| PaySim | Luật rút hết số dư | 100,00% | 96,38% | 98,15% | — |
| PaySim | Random Forest trước giao dịch | 99,94% | 99,81% | 99,87% | 0,999996 |
| PaySim | XGBoost trước giao dịch | 96,66% | 99,38% | 98,00% | 0,9958 |
| PaySim | Random Forest chỉ dùng số tiền và loại giao dịch | 82,05% | 22,56% | 35,39% | 0,3578 |
| PaySim | Autoencoder trước giao dịch | 8,39% | 38,50% | 13,78% | 0,0810 |
| PaySim | Isolation Forest trước giao dịch | 33,03% | 50,50% | 39,94% | 0,2306 |
| Fraud Ecommerce | Luật tái sử dụng thiết bị | 22,91% | 35,30% | 27,79% | — |
| Fraud Ecommerce | Logistic Regression | 22,47% | 32,21% | 26,47% | 0,1355 |
| Fraud Ecommerce | Random Forest | 22,12% | 32,88% | 26,45% | 0,1313 |
| Fraud Ecommerce | XGBoost | 22,99% | 34,53% | 27,60% | 0,1411 |
| Fraud Ecommerce | Autoencoder | 17,67% | 27,85% | 21,62% | 0,1241 |
| Fraud Ecommerce | Isolation Forest | 16,08% | 36,94% | 22,41% | 0,0998 |

Trên PaySim, Random Forest chính thức chỉ dùng loại, số tiền, số dư ban đầu của hai bên và tỷ lệ rút. Mô hình bắt 1.597/1.600 ca với 1 cảnh báo nhầm, so với 1.542/1.600 ca và 0 cảnh báo nhầm của luật rút hết số dư. Kết quả F1 99,91% thuộc cấu hình cũ dùng cả số dư sau giao dịch. Phép đối chứng bỏ toàn bộ trường số dư đạt F1 35,39%. PaySim mô phỏng dấu hiệu rút cạn số dư rất rõ.

Trên Fraud Ecommerce, luật thiết bị đạt F1 cao nhất trong các phương pháp đã thử. Tỷ lệ gian lận của Ecommerce thay đổi từ 11,42% ở train xuống 4,56% ở test. Các điểm số mô tả từng kịch bản và tập test cụ thể.

Chi tiết ngưỡng, số mẫu và confusion matrix cho các đối chứng nằm trong `data/experiments/paysim_comparison.json` và `data/experiments/ecommerce_comparison.json`. Tệp `*_metrics.json` ghi kết quả lần phát hành gần nhất của Airflow. Tệp `paysim_post_metrics.json` giữ kết quả lịch sử dùng số dư sau giao dịch.

## Thử nghiệm CatBoost trên Fraud Ecommerce

Hai phiên bản CatBoost dùng cùng tham số, cùng cách chia theo thời gian và cùng 22.667 giao dịch test. Bản gốc dùng tập đặc trưng đang có, gồm số lần thiết bị từng mua. Bản mở rộng bổ sung số giao dịch trước đó theo thiết bị và IP trong 1 giờ và 24 giờ, thời gian từ lần sử dụng thiết bị trước và tổng số lần IP xuất hiện. Chỉ giao dịch có timestamp sớm hơn mới được tính vào lịch sử. Mã thiết bị và IP được dùng để tổng hợp số đếm, còn mô hình nhận các đặc trưng đã tổng hợp. CatBoost nhận trực tiếp trường phân loại nguồn truy cập và trình duyệt. [Bài báo CatBoost](https://papers.nips.cc/paper_files/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html)

| Phương pháp | F1 | AP | Precision top 100/ngày | Ca gian lận trong 8.324 lượt duyệt |
| --- | ---: | ---: | ---: | ---: |
| CatBoost với đặc trưng gốc | 27,57% | 0,1441 | 7,16% | 596 |
| CatBoost bổ sung lịch sử thiết bị và IP | 22,16% | 0,1093 | 6,08% | 506 |

Ngưỡng F1 được chọn trên validation. Ở phép mô phỏng duyệt, mỗi ngày xếp hạng các giao dịch test và lấy tối đa 100 giao dịch có điểm cao nhất. Hai mô hình có cùng số lượt duyệt. Bản mở rộng bắt ít hơn 90 ca trong cùng ngân sách. CatBoost với đặc trưng gốc đạt AP cao hơn mức 0,1411 của XGBoost trên cùng lần chia, còn luật thiết bị giữ F1 cao nhất ở 27,79%. Các kết quả mô tả một lần chia theo thời gian. Cả hai phiên bản CatBoost được đánh giá ngoại tuyến.

Mở **Kết quả mô hình → Fraud Ecommerce** trên Dashboard. Script lưu báo cáo `ecommerce_history.json`, cùng hai model `.cbm`, trong `data/experiments`.

Chạy lại trong môi trường Python đã có các thư viện huấn luyện của dự án.

```powershell
python -m pip install catboost==1.2.10
python -m scripts.benchmark_ecommerce_history
```

## Kết quả streaming trên máy demo

Đây là số đo gốc của cấu hình demo nhẹ trước khi chuyển PaySim sang các trường trước giao dịch. Ba lượt đầu phát với `PRODUCER_DELAY=0`. Spark và PostgreSQL xử lý đủ 116.217 giao dịch. Confusion matrix của Random Forest trên hai tập test khớp kết quả offline của cấu hình gốc.

| Lượt chạy | Đã ghi PostgreSQL | Cảnh báo | Thông lượng đầu cuối | Độ trễ p95 |
| --- | ---: | ---: | ---: | ---: |
| PaySim test | 43.550 | 1.599 | 1.195 giao dịch/giây | 21,99 giây |
| Fraud Ecommerce test | 22.667 | 1.537 | 1.229 giao dịch/giây | 10,98 giây |
| Dữ liệu tự sinh | 50.000 | 23 | 1.260 giao dịch/giây | 24,87 giây |
| Tự sinh, phát khoảng 93 giao dịch/giây | 2.000 | 1 | 86 giao dịch/giây | 2,13 giây |

Trong lượt tự sinh với model PaySim trước giao dịch, hệ thống bắt 14/50 ca ở pha đầu và 0/261 ca ở pha sau. Pha sau vừa có tỷ lệ gian lận cao hơn, vừa đổi từ mẫu rút gần hết số dư sang mẫu để lại nhiều số dư hơn. Bằng chứng của phiên bản mới nằm trong `data/experiments/synthetic-pre-01.json`.

Báo cáo từng lượt nằm trong `data/experiments/paysim-test-01.json`, `ecommerce-test-01.json`, `synthetic-load-01.json` và `synthetic-paced-01.json`. Ở lượt phát tối đa, hàng đợi Kafka góp phần làm p95 tăng.

## Chạy lại demo trên Windows

Mở PowerShell ở thư mục chứa `docker-compose.demo.yml`. Trong workspace này, ba file CSV và hai model đã nằm trong `data/`. Có thể mở `start_demo.bat` để khởi động và phát một đoạn PaySim từ `step=601`.

Để chủ động phát lại từng nguồn, khởi động các dịch vụ bằng lệnh sau.

```powershell
$env:FRAUD_MODEL_SOURCES = 'paysim,ecommerce'
docker compose -f docker-compose.demo.yml up -d transaction_consumer streamlit fastapi mlflow
```

Các lệnh dưới đây phát toàn bộ tập test PaySim, toàn bộ tập test Ecommerce và toàn bộ tập tự sinh. Chạy từng lượt riêng khi đo hiệu năng. Dùng REPLAY_ID mới nếu chạy lại để có kết quả đo riêng.

```powershell
$composeArgs = @('compose', '-f', 'docker-compose.demo.yml')

docker @composeArgs run --rm -T --no-deps -e DATASET_SOURCE=paysim -e DATASET_PATH=data/experiments/paysim_test.csv -e REPLAY_ID=paysim-test-02 -e PRODUCER_DELAY=0 producer
docker @composeArgs exec -T transaction_consumer python -m scripts.replay_report paysim-test-02 --expected 43550 --timeout 180

docker @composeArgs run --rm -T --no-deps -e DATASET_SOURCE=ecommerce -e 'REPLAY_MIN_PURCHASE_TIME=2015-09-14 02:11:34' -e REPLAY_ID=ecommerce-test-02 -e PRODUCER_DELAY=0 producer
docker @composeArgs exec -T transaction_consumer python -m scripts.replay_report ecommerce-test-02 --expected 22667 --timeout 180

docker @composeArgs run --rm -T --no-deps -e DATASET_SOURCE=synthetic -e REPLAY_ID=synthetic-load-02 -e PRODUCER_DELAY=0 producer
docker @composeArgs exec -T transaction_consumer python -m scripts.replay_report synthetic-load-02 --expected 50000 --phase-boundary 25000 --timeout 180
```

Mở [Dashboard](http://localhost:8501) và vào **Giao dịch** để lọc theo nguồn hoặc tìm theo mã lượt phát. Chọn mã trong **Xem chi tiết giao dịch** để xem hai điểm mô hình. Khi model đã nạp, Random Forest quyết định cảnh báo và Autoencoder ghi thêm điểm để đối chiếu. Dữ liệu tự sinh dùng model PaySim vì có cùng các trường số dư. Luật là phương án khi dữ liệu không đủ để chấm hoặc model tương ứng chưa được nạp. Blacklist Redis dùng cho giao dịch API và tắt cho replay theo mặc định.

Dùng `stop_demo.bat` để dừng các container và giữ dữ liệu cùng checkpoint cho lần mở lại.

Trong mục **Trình diễn**, nút **Tạm dừng** và **Tiếp tục** điều khiển các lượt phát dùng chung Redis của demo. Tạm dừng giữ vị trí của từng lượt để phát tiếp. Khi Dashboard báo đang chờ lượt mới, dùng lệnh replay để bắt đầu một lượt khác.

## Duyệt cảnh báo và theo dõi mô hình

Trong **Duyệt cảnh báo**, lọc theo nguồn và kết luận hoặc nhập chính xác mã giao dịch. Chọn một nguồn để ưu tiên theo điểm Random Forest. Mỗi lần lưu hoặc mở lại tạo một dòng lịch sử trong PostgreSQL. Kết luận của người duyệt là dữ liệu riêng với cờ cảnh báo của mô hình và nhãn gốc của tập dữ liệu.

Trong chi tiết giao dịch, TreeSHAP dùng gói Random Forest cùng phiên bản với điểm đã ghi. Dashboard chỉ hiển thị đóng góp khi tổng đóng góp cộng điểm nền khớp với điểm đã lưu. Từ lần phát hành tiếp theo, gói huấn luyện lưu thêm bản theo mã phiên bản trong `data/experiments/model_versions`. Giao dịch Fraud Ecommerce lưu từ trước khi có các cột lịch sử cần phát lại để lấy đủ đầu vào giải thích. [Tài liệu TreeSHAP](https://shap.readthedocs.io/en/stable/generated/shap.TreeExplainer.html)

Trang **Theo dõi mô hình** so sánh hai khoảng liền nhau theo thời điểm nhận, cùng nguồn và phiên bản. PSI so sánh 10 nhóm điểm và cần ít nhất 100 điểm ở mỗi khoảng. Mức 0,25 là ngưỡng gợi ý kiểm tra. Cảnh báo Recall cần ít nhất 20 ca có nhãn gian lận mỗi khoảng, mức giảm ít nhất 10 điểm phần trăm và kiểm định Fisher một phía với p nhỏ hơn 0,05. Kết quả người duyệt tính tỷ lệ xác nhận trong các cảnh báo đã kết luận. Xem **Thử nghiệm tự sinh hai pha** để trình diễn thay đổi từ 14/50 ca bắt được sang 0/261.

Để cập nhật từ bản demo cũ, dựng lại riêng image Streamlit với `docker compose -f docker-compose.demo.yml build streamlit`, rồi chạy lại các dịch vụ Streamlit và Spark consumer với cùng cấu hình Compose đã dùng. Spark tiếp tục từ checkpoint hiện có.

## Ghi kép và phát hành mô hình

Để chạy Spark với Delta Lake trên SeaweedFS tương thích S3, dùng tệp Compose bổ sung. Cấu hình này chạy trên mạng Docker nội bộ.

```powershell
$env:FRAUD_MODEL_SOURCES = 'paysim,ecommerce'
$lakeArgs = @('compose', '-f', 'docker-compose.demo.yml', '-f', 'docker-compose.lakehouse.yml')
docker @lakeArgs up -d transaction_consumer streamlit fastapi mlflow
docker @lakeArgs run --rm -T --no-deps -e DATASET_SOURCE=paysim -e DATASET_PATH=data/experiments/paysim_test.csv -e REPLAY_ID=lakehouse-check-02 -e PRODUCER_DELAY=0 -e REPLAY_LIMIT=6000 producer
docker @lakeArgs exec -T transaction_consumer python -m scripts.replay_report lakehouse-check-02 --expected 6000 --timeout 180
docker @lakeArgs exec -T transaction_consumer spark-submit --master 'local[2]' --driver-memory 600m scripts/verify_lakehouse.py lakehouse-check-02 --expected 6000
```

DAG `model_weekly_retrain` chạy hai lượt huấn luyện, ghi chỉ số vào MLflow và chỉ công bố bundle sau khi MLflow hoàn thành ghi. Spark kiểm tra bundle giữa các micro-batch và lưu mã phiên bản trong kết quả. DAG `blacklist_daily_refresh` cập nhật Redis từ các bản ghi có nhãn trong cửa sổ lịch sử được cấu hình bằng `BLACKLIST_MAX_STEP`.

Lượt `lakehouse-paysim-01` khớp 6.000 giao dịch và 404 cảnh báo giữa PostgreSQL và Delta theo mã sự kiện, phiên bản và cờ cảnh báo. Hai tác vụ `publish_paysim` và `publish_ecommerce` đã chạy thành công. Phép thử tiếp theo ghi 60 giao dịch trước và 60 giao dịch sau khi phát hành Ecommerce. Cùng một container Spark ghi đúng phiên bản cũ và mới tương ứng. Kết quả tải lịch sử của demo nhẹ ở bảng trên được đo riêng với phép kiểm chứng ghi kép. Tệp bằng chứng gồm `lakehouse_verification.json`, `airflow-verification.log` và `mlops_verification.json` trong `data/experiments`.

Lượt `paysim-pre-02` phát lại đủ 43.550 giao dịch với model trước giao dịch. Kết quả Spark khớp với thí nghiệm offline, gồm 1.597 TP, 1 FP, 3 FN và 41.949 TN. DAG blacklist cũng vượt kiểm thử trên Redis riêng, với 234 tài khoản khớp cửa sổ kiểm chứng.

Ghi kép là hai thao tác riêng có thể thử lại. PostgreSQL dùng khóa duy nhất cho sự kiện và Delta dùng mã ứng dụng cùng số micro-batch. Kafka phát cảnh báo theo cơ chế có thể gửi lại, với `delivery_id` để bên nhận đối chiếu.

## Tái tạo dữ liệu và model

Sinh lại đúng tập tự sinh 50.000 dòng, gồm 50 ca ở nửa đầu và 261 ca ở nửa sau. Kết quả từng pha phụ thuộc seed, tỷ lệ đặt trước và số dòng.

```powershell
python -m scripts.generate_demo_data 50000 --seed 42 --fraud-rate 0.002 --later-fraud-rate 0.01
```

Đặt hai CSV nguồn tại `data/paysim.csv` và `data/Fraud_Data.csv`. Huấn luyện bằng image của consumer để lưu model với cùng phiên bản NumPy và scikit-learn mà Spark sẽ dùng.

```powershell
python -m scripts.prepare_paysim_replay
docker compose -f docker-compose.demo.yml build transaction_consumer
$modelImage = docker compose -f docker-compose.demo.yml config --images transaction_consumer
$trainingMount = "type=bind,source=$($PWD.Path),target=/app"
docker run --rm --mount $trainingMount -w /app -e OPENBLAS_NUM_THREADS=2 -e OMP_NUM_THREADS=2 --entrypoint /bin/sh $modelImage -ec 'pip install --no-deps xgboost-cpu==2.1.4 && python -m scripts.benchmark_fraud paysim --input data/paysim.csv --compare && python -m scripts.benchmark_fraud ecommerce --input data/Fraud_Data.csv --compare'
```

Demo đo từ timestamp khi producer gửi sự kiện tới timestamp ghi PostgreSQL. Kết quả phụ thuộc cấu hình máy, tải, kích thước micro-batch và các container đang chạy. Demo nhẹ dùng Kafka, Spark và PostgreSQL, còn cấu hình Lakehouse đầy đủ là một phép đo khác.
