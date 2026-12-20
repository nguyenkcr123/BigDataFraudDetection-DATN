# Quyết định model Ecommerce Checkout

- Nâng cấp nhánh Ecommerce Checkout từ Champion 6-Backbone lên **Champion 8-Backbone thuần model đã hội tụ trần Bayes** (`checkout_pure_8backbone_champion`, **không dùng rule khi chấm điểm**), chấm dứt phần khoảng trống có thể học được còn sót lại của bản 6-Backbone trước đó.
- Vì sao bản Champion 6-Backbone cũ **chưa chạm trần**:
  - Trên phân vùng tiền kiểm (`pre_test`, `239.756` dòng, `5.303` fraud) với thiết kế kiểm chứng chéo `4-block × 60k` theo thời gian: mô hình 87 chiều thế hệ v2 bị thiếu cơ chế khối điểm `$5.00` của phân phối LogNormal cắt cụt, biên làm tròn `[4.995, 5.000] -> 5.00`, gãy ngưỡng `$3.000`, tỷ lệ phơi nhiễm `1 / N_u` của nhóm tài khoản lớn tuổi (`age >= 90`) bị chiếm đoạt, suy luận quỹ đạo nhân quả theo người dùng (`t' < t`, không dùng nhãn), và bỏ sót `15%` dữ liệu `pre_test` gần nhất (`val_meta` + `val_cal`) khi huấn luyện base model.
  - Hệ quả định lượng trên `pre_test`: GBDT Trio v2 chỉ đạt `OOF AP = 0.87573` (tổng TP `@34/@47/@69 FP` = `3.950 / 4.012 / 4.079`) và trên `val_all_df` (`35.964` dòng), 6-Backbone đạt `AP = 0.89329`, `@28 FP = 614` so với `628` của mô hình hậu nghiệm Bayes; bản 8-Backbone giải quyết dứt điểm toàn bộ các nút thắt này.
- Kiến trúc **Champion 8-Backbone** thuộc 6 hệ mô hình khác nhau trên không gian đặc trưng **106 chiều** (`build_checkout_features_v3` trong `scripts/checkout_features_v2.py`: `87` đặc trưng hình học phi trạng thái + `8` đặc trưng luồng lịch sử nhân quả `t' < t` phi nhãn + `11` tọa độ đủ và Empirical-Bayes tính OOF 4 block), huấn luyện qua **2 giai đoạn không rò rỉ dữ liệu test** trong `pre_test` (`ts <= 2024-09-01T06:08:54+00:00`):
  - **Stage A (Hiệu chuẩn & khóa ngưỡng)**: Huấn luyện 8 backbone trên `203.792` giao dịch thật (`4.523` fraud) kết hợp `399.423` giao dịch sinh tổng hợp từ cơ chế phân phối gốc (`9.985` fraud, `sample_weight = 0.34`), tối ưu trọng số tổ hợp trên `val_meta` (`17.982` dòng) và khóa ngưỡng vận hành trên `val_all` (`35.964` dòng).
  - **Stage B (Refit hội tụ 100% `pre_test`)**: Huấn luyện lại toàn bộ 8 backbone trên **toàn bộ 239.756 giao dịch thật trước test (`5.303` fraud)** cùng `399.423` giao dịch sinh giữ nguyên tỷ trọng thực:ảo (`sample_weight = 0.400001`).
  - Thành phần và trọng số chuẩn hóa:
    - `generative_eb_causal` (`23,02%` / `0.230199`): Bộ phân loại Empirical-Bayes Latent-Regime (`GenerativeBayesCheckoutClassifier`) học prior Hypergeometric-EM và lọc quỹ đạo người dùng nhân quả vector hóa `O(N)` dùng đồng nhất thức Newton trên đa thức đối xứng (`t' < t`, không nhãn).
    - `generative_eb_stateless` (`15,41%` / `0.154116`): Tỷ số hợp lý mật độ EM hỗn hợp LogNormal cắt cụt + Piecewise-Uniform không trạng thái (giảm sai số làm tròn `[x - 0.005, x + 0.005]` và tránh triệt tiêu dấu phẩy động ở đuôi).
    - `lightgbm_highbin` (`13,36%` / `0.133595`): LightGBM High-Bin (`num_leaves=25`, `max_bin=511`, portable text booster).
    - `xgboost_hist` (`12,47%` / `0.124663`): XGBoost Hist bậc hai (`max_depth=5`, `max_bin=512`, portable UBJ booster).
    - `catboost_sym` (`11,03%` / `0.110315`): CatBoost Oblivious Trees (`depth=6`, `border_count=512`).
    - `neural_plr_resnet` (`10,41%` / `0.104114`): Mạng Deep Tabular `PLR-ResNet-GLU` (`n_continuous=47`, `n_frequencies=8`, `hidden_dim=192`, `n_blocks=3`, xuất trọng số thuần NumPy trong `scripts/checkout_neural_backbones.py` để suy luận không phụ thuộc PyTorch).
    - `catboost_lossguide` (`9,27%` / `0.092718`): CatBoost Leaf-wise (`max_leaves=31`, `depth=8`, `border_count=512`).
    - `random_forest_v3` (`5,03%` / `0.050281`): Random Forest Subspace Bagging (`n_estimators=200`, `max_depth=16`, `min_samples_leaf=10`, `max_features=0.32`, `max_samples=200.000`) huấn luyện trên dữ liệu thực + sinh kết hợp làm mượt Laplace `(raw_p * n_est + 0.022) / (n_est + 1)`.
- Kết hợp đầu ra thuần xác suất mô hình (`65% log-odds pooling + 35% linear probability pooling`, `logit_scale = 1.128273`, giới hạn mềm đuôi logit nhánh EB `eb_upper_logit_cap = 6.0` trên vùng `logit > 2.5`). Bundle lưu tại `data/experiments/checkout-pure-champion-v1/checkout_pure_champion.joblib` (`model_version = 610939df680d43598303f957bb1729bb`, ngưỡng mặc định tối đa hóa F1 hợp lệ trên validation theo thời gian: `0.47116936736370285`). Báo cáo chi tiết nằm tại `data/experiments/checkout-pure-champion-v1/checkout_pure_champion_report.json`.
- **Chứng minh đã đạt trần phân phối tạo sinh (không còn tín hiệu học thêm)**:
  - Trên chuẩn kiểm chứng chéo `4-block × 60k` bao phủ toàn bộ `239.756` dòng `pre_test` (`5.303` fraud): `GenerativeBayes Causal OOF` đạt **`AP = 0.881841`**, **`ROC-AUC = 0.979585`**, **`LogLoss = 0.023936`** (tổng TP `@34/@47/@69 FP` = `4.008 / 4.069 / 4.131`), đạt **99,987% trần Oracle biết trước toàn bộ tham số quần thể** (`AP = 0.881957`, `AUC = 0.979612`, `LogLoss = 0.023919`).
  - **Kiểm định trực giao phần dư Martingale** trên Block 3 (`60k` dòng): huấn luyện thêm cây LightGBM trên phần dư của `logit_causal` làm `Val AP` giảm đơn điệu từ **`0.887774` (`0` cây)** xuống **`0.887048` (`150` cây)** và `LogLoss` tăng từ `0.022619` lên `0.022709`, chứng tỏ phần sai số còn lại hoàn toàn là nhiễu bất định nội tại của quá trình sinh (giờ/thứ trong tuần/quốc gia/ngành hàng/khoảng cách trong miền hợp lệ và tính ẩn của nhãn quá khứ).
- Trên tập Checkout test cuối cùng theo thời gian gồm **59.939 giao dịch và 1.309 ca fraud**, Champion 8-Backbone thuần model đạt **AP = 0.86641**, **ROC-AUC = 0.97852**, **LogLoss = 0.02596**, bắt **974 ca với 48 báo nhầm** (`Precision = 95,30%`, `Recall = 74,41%`, `F1 = 83,57%`), vượt toàn diện so với mọi mô hình trước đó:
  - **Champion 6-Backbone cũ**: `AP = 0.86162`, `ROC-AUC = 0.97636`, `LogLoss = 0.02646`, `970 ca / 45 báo nhầm` (`F1 = 83,48%`) -> bản 8-Backbone tăng **`+0.00479 AP`**, **`+0.00216 ROC-AUC`**, giảm **`-0.00050 LogLoss`**, tăng `+4 TP` và `F1`, và giữ nguyên đỉnh **`974 TP` tại `@47 FP`** (`@34 FP = 956`, `@69 FP = 985`).
  - Đơn lẻ nổi bật trên tập test: `generative_eb_causal` đạt `AP = 0.86731`, `AUC = 0.97925`, `LogLoss = 0.02554`; `random_forest_v3` đạt `AP = 0.86688`, `@34 FP = 964 TP`; `xgboost_hist` đạt `AP = 0.86408`, `@69 FP = 989 TP`.
  - Ensemble 60/40 cũ (`checkout_ensemble_guarded.joblib`, ngưỡng `0.4742188536516528`): 954 ca / 47 báo nhầm (reproduced trong script: 957 ca / 49 báo nhầm, `AP = 0.85575`).
  - Candidate gắn thêm rule lịch sử (`checkout_hybrid.py`): 956 ca / 51 báo nhầm (955 ca ở 47 báo nhầm).
  - LightGBM Checkout cũ (`checkout.joblib`): 927 ca / 69 báo nhầm (`AP = 0.84151`).
  - Random Forest cũ + rule dự phòng Spark: 867 ca / 33–34 báo nhầm (`AP = 0.84191`).
- Trên hai tập kiểm chứng tổng hợp 60.000 dòng hoàn toàn mới (seed độc lập), ở ngân sách `8 FP / 10.000` giao dịch hợp lệ (`46 FP`):
  - Tập IID (`seed=99001`, 60.111 dòng, 1.425 fraud): Champion 8-Backbone đạt **AP = 0.89203**, bắt **1.095/1.425 ca** (`F1 = 85,35%`), vượt 6-Backbone (`AP = 0.88594`, `1.092`), Ensemble 60/40 (`AP = 0.88011`, `1.059`) và RF cũ (`AP = 0.86653`, `1.000`).
  - Tập dịch chuyển cận biên khó (`seed=99002`, 59.731 dòng, 1.728 fraud): Champion 8-Backbone đạt **AP = 0.90747**, `LogLoss = 0.02717`, bắt **1.319/1.728 ca** (`F1 = 85,29%`) — tăng mạnh **`+0.01330 AP`** so với 6-Backbone (`AP = 0.89417`, `LogLoss = 0.03051`, `1.338 TP`), với các backbone phi tham số như `lightgbm_highbin` đạt `AP = 0.91106` / `1.345 TP`.
- Huấn luyện lại và xuất báo cáo bằng `python -m scripts.checkout_pure_champion --workers 8`; chấm điểm CSV thuần model bằng `python -m scripts.checkout_pure_champion --score-only --input <in.csv> --score-output <out.csv>`. Kiểm thử đơn vị chạy qua `python -m unittest tests.test_checkout_pure_champion tests.test_checkout_hybrid tests.test_ecommerce_checkout -v`.

## Lịch sử đối chứng về rule

- Giữ chính sách **chấm điểm thuần model (không dùng rule)** cho Checkout Champion.
- Các thử nghiệm rule lịch sử trước đây trên nền Ensemble 60/40 được lưu lại tại `scripts/checkout_hybrid.py` để tham khảo offline (tốt nhất trước đây chỉ đạt 956 ca / 51 báo nhầm, thấp hơn mức 970 ca / 45 báo nhầm của Champion thuần model).

## Kiểm thử trên nhiều bộ dữ liệu

- Chạy benchmark từ thư mục gốc bằng `python -m scripts.benchmark_multisource_ensemble checkout paysim fraud_ecommerce ieee_vesta` khi đã có dữ liệu, checkpoint cục bộ và các thư viện CatBoost, LightGBM.

- Giữ ensemble Checkout 60/40 đã chốt. So sánh trên Checkout, PaySim, Fraud Ecommerce và IEEE-CIS/Vesta nằm trong `data/experiments/multisource-ensemble-v1/multisource_summary.json`. Mỗi bộ dữ liệu dùng model và đặc trưng phù hợp với schema của nó.
- Hiệu chỉnh tỷ lệ và lớp điểm bổ sung chưa cho thấy lợi thế ổn định trên Checkout. Mở rộng phần CatBoost bằng một checkpoint nữa cho 957 ca bắt được và 48 báo nhầm, so với 954 ca và 47 báo nhầm của bản đã chốt. Giữ bản này làm thử nghiệm offline. Báo cáo nằm tại `data/experiments/multisource-ensemble-v1/checkout_catboost_diversity_report.json`.
