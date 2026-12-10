# Thành viên 3: Domain mới & Đối chiếu kết quả

## Phạm vi công việc

Theo phân công nhóm (xem `Thanh_vien_2_Phan_cong/THỐNG KÊ XÁC SUẤT CHUYÊN SÂU - TIỂU LUẬN.md`), bạn đảm nhận:

| Giai đoạn | Công việc |
|-----------|-----------|
| **1** | Hỗ trợ chốt tiêu chí chọn domain mới; tìm sẵn 1 bộ dữ liệu chuỗi thời gian nhỏ gọn, sạch, dễ tiền xử lý |
| **2** | Tiền xử lý dữ liệu domain mới về đúng định dạng input (tensor/array) mà code paper yêu cầu |
| **3** | Chạy thử nghiệm kiểm định bậc 1 trên dữ liệu domain mới bằng đúng pipeline mà Thành viên 2 đã cấu hình |
| **4** | Phân tích kết quả trên domain mới (dữ liệu thực tế có thỏa mãn Markov bậc 1 không?) và viết phần kết luận so sánh |

## Pipeline đã sẵn sàng từ Thành viên 2

**Module chính:** `Thanh_vien_2_Phan_cong/Thanh_vien_2_Thuc_nghiem/kaggle/markov_test_kaggle.py`

**Cấu hình chuẩn (không cần thay đổi):**
```python
config = MarkovTestConfig(
    n_obs=T,              # Độ dài chuỗi (tự động từ dữ liệu)
    x_dims=d,             # Số chiều (tự động từ dữ liệu)
    test_lag=1,           # Kiểm định bậc 1
    chunks=3,             # L = 3
    n_proj=1000,          # B = 1000
    n_gen=100,            # M = 100
    max_lag_q=10,         # Q = 10
    lr=0.005,
    num_h=40,             # Hidden units (40 cho dữ liệu thực tế)
    n_iter=6000,
    cv_numk=[1, 3, 5, 7], # G candidates
    bootstrap_reps=1000,
    alpha=0.05
)
```

**Quy trình chạy:**
```python
from markov_test_kaggle import MarkovTestConfig, run_real_cv, run_real_test

# 1. Chuẩn bị dữ liệu: mảng NumPy 2D shape (T, d), dtype float64, không NaN/Inf
series = your_preprocessed_data  # shape (T, d)

# 2. Cross-validation chọn số thành phần G
config = MarkovTestConfig(n_obs=series.shape[0], x_dims=series.shape[1])
k_fwd, k_bwd = run_real_cv(config, series)

# 3. Chạy kiểm định đầy đủ
config.k_forward = k_fwd
config.k_backward = k_bwd
result = run_real_test(config, series)

# 4. Kết quả
print(f"p-value: {result['p_value']}")
print(f"S_hat: {result['s_hat']}, c_alpha: {result['c_alpha']}")
print(f"Bác bỏ H₀: {result['reject_h0']}")
```

## Định dạng dữ liệu đầu vào yêu cầu

| Yêu cầu | Chi tiết |
|---------|----------|
| **Kiểu dữ liệu** | `numpy.ndarray` 2D |
| **Shape** | `(T, d)` - T mốc thời gian, d biến/đặc trưng |
| **Dtype** | `float64` |
| **Chất lượng** | Không NaN, không Inf, đã khử mùa vụ (nếu có), đã chuẩn hóa nếu cần |
| **Độ dài T** | Khuyến nghị T ≥ 300 (để chia 3 chunks đều) |

## Các bước thực hiện Giai đoạn 1-2

### 1. Chọn Domain mới
Tiêu chí đề xuất:
- Dữ liệu chuỗi thời gian thực tế, đa chiều (d ≥ 2)
- Có ý nghĩa kiểm định Markov bậc 1 (ví dụ: tài chính, khí tượng, y sinh, IoT...)
- Dữ liệu công khai, sạch, dễ tiền xử lý
- Kích thước vừa phải (T ~ 300-1000, d ~ 3-20)

**Gợi ý domain:**
- **Stock returns** (multi-asset): Yahoo Finance, d=5-10, T=500+
- **Air quality** (multi-sensor): UCI Air Quality, d=10-15
- **Physiological signals**: EEG/ECG multi-channel, d=10-64
- **Energy consumption**: Building multi-meter, d=5-20
- **Crypto returns**: Multi-coin, d=5-20

### 2. Tiền xử lý dữ liệu
```python
import numpy as np
import pandas as pd

# Ví dụ quy trình chung
df = pd.read_csv("your_data.csv", parse_dates=["timestamp"])
df = df.set_index("timestamp").sort_index()

# Xử lý missing values
df = df.interpolate(method="time").dropna()

# Khử mùa vụ (nếu có chu kỳ rõ rệt)
# from statsmodels.tsa.seasonal import seasonal_decompose
# result = seasonal_decompose(df[col], period=12, extrapolate_trend='freq')
# df[col] = df[col] - result.seasonal

# Chuẩn hóa (tùy chọn, khuyến nghị)
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
df_scaled = pd.DataFrame(scaler.fit_transform(df), columns=df.columns, index=df.index)

# Xuất mảng NumPy
series = df_scaled.values.astype(np.float64)
np.save("domain_new_data.npy", series)
```

## Kết quả tham chiếu từ Paper gốc (để so sánh Giai đoạn 4)

| Dữ liệu | Kích thước | Kết quả Paper (k=1) | Kết quả tái lập TV2 |
|---------|------------|---------------------|---------------------|
| Temperature (7cityMonth.dat) | T=540, d=7 | p = 0.110 (Chấp nhận H₀) | p = 0.203 (Chấp nhận H₀) |
| VAR(3) seed=0 | T=500, d=3 | Bác bỏ H₀ (bậc 3) | p = 0.024 (Bác bỏ H₀) |

**Ngưỡng quyết định:** α = 0.05
- p-value > 0.05 → Chấp nhận H₀ (dữ liệu phù hợp Markov bậc 1)
- p-value ≤ 0.05 → Bác bỏ H₀ (dữ liệu vi phạm Markov bậc 1)

## Cấu trúc thư mục đề xuất cho Thành viên 3

```
Thanh_vien_3_Domain_moi/
├── README.md                        # File này
├── Data_Sourcing/
│   ├── domain_selection.md          # Ghi lý do chọn domain, link nguồn dữ liệu
│   ├── raw_data/                    # Dữ liệu gốc tải về
│   └── preprocessing.ipynb          # Notebook tiền xử lý
├── Processed_Data/
│   └── domain_new_data.npy          # Mảng (T, d) float64 sẵn sàng chạy test
├── Experiments/
│   ├── run_markov_test.py           # Script chạy kiểm định (dùng pipeline TV2)
│   └── results.json                 # Kết quả: p_value, s_hat, c_alpha, reject_h0, k_fwd, k_bwd
├── Analysis/
│   ├── result_interpretation.md     # Giải thích kết quả trên domain mới
│   └── comparison_with_paper.md     # So sánh với kết quả Temperature & VAR(3) của paper
└── Final_Report_Section.md          # Phần kết luận so sánh cho tiểu luận
```

## Lưu ý quan trọng

1. **Môi trường chạy:** Khuyến nghị chạy trên **Kaggle** (CPU kernel, TensorFlow 2.x) như Thành viên 2 đã test. File `markov_test_kaggle.py` đã được vá tương thích TF 2.x.
2. **Thời gian chạy:** ~10-15 phút cho CV + ~5-10 phút cho test (tùy T, d).
3. **Cross-validation:** Sẽ tự động chọn `k_forward` và `k_backward` từ `[1, 3, 5, 7]`.
4. **Tái lập:** Nếu muốn kiểm tra lại, dùng `Thanh_vien_2_Phan_cong/Thanh_vien_2_Thuc_nghiem/scripts/test_local_pipeline.py` để verify tính đúng đắn.

## Liên hệ phối hợp

- Thành viên 2 đã chuẩn bị xong pipeline, dữ liệu mẫu, kết quả paper → xem folder `Thanh_vien_2_Phan_cong/Thanh_vien_2_Thuc_nghiem/`
- Thành viên 1 sẽ viết phần lý thuyết & biên tập tổng thể → xem folder `Thanh_vien_1_Ly_thuyet_Vi_du/`

---

**Hạn chót Giai đoạn 1-2:** Hoàn thành tiền xử lý và chạy xong kiểm định trên domain mới.
**Hạn chót Giai đoạn 3-4:** Viết phần phân tích & kết luận so sánh.