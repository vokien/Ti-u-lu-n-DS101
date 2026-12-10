# Tiểu Luận DS101: Thống kê và Xác suất chuyên sâu - Kiểm định tính chất Markov

## Tổng quan dự án

Đây là repository cho tiểu luận môn **DS101 Thống kê và Xác suất chuyên sâu**, thực hiện lại và mở rộng paper:

> **Zhou, Y., Shi, C., Li, L., & Yao, Q. (2023).** *Testing for the Markov Property in Time Series via Deep Conditional Generative Learning*. JRSSB, 85(4), 1204-1222.

**Paper:** https://academic.oup.com/jrsssb/article/85/4/1204/7206744  
**Video tham chiếu:** https://www.youtube.com/watch?v=c2-QsPyT-FQ

---

## Phân công nhóm (3 thành viên)

| Thành viên | Vai trò | Thư mục |
|------------|---------|---------|
| **Thành viên 1** | Lý thuyết tinh gọn & Ví dụ trực quan | `Thanh_vien_1_Ly_thuyet_Vi_du/` |
| **Thành viên 2** | Chốt Scope & Tái lập Code Paper gốc | `Thanh_vien_2_Phan_cong/` |
| **Thành viên 3** | Domain mới & Đối chiếu kết quả | `Thanh_vien_3_Domain_moi/` |

---

## Cấu trúc Repository

```
DS101_Thesis/
├── README.md                                    # File này
├── .gitignore
├── Thanh_vien_1_Ly_thuyet_Vi_du/                # Thành viên 1: Lý thuyết & Ví dụ
│   ├── README.md                                # Hướng dẫn chi tiết cho TV1
│   ├── Video_Summary.md                         # (TV1 tạo) Tóm tắt video
│   ├── Visual_Examples/                         # (TV1 tạo) Code ví dụ minh họa
│   ├── Generative_Model_Explainer.md            # (TV1 tạo) Diễn giải MDN tiến-lùi
│   └── Thieu_Luan_Final/                        # (TV1 tạo) Bản hoàn chỉnh tiểu luận
├── Thanh_vien_2_Phan_cong/                      # Thành viên 2: Scope & Repro Paper
│   ├── Báo_cáo_Tổng_hợp_4_Giai_đoạn_Thành_viên_2.docx    # Báo cáo Word
│   ├── Zhou_2023_Phạm_vi_Thành_viên_2_Hợp_nhất.md        # Tài liệu gộp song ngữ
│   ├── Bai_bao_Zhou_2023_Markov_Test.pdf                 # PDF bài báo gốc
│   ├── THỐNG KÊ XÁC SUẤT CHUYÊN SÂU - TIỂU LUẬN.md       # Phân công gốc
│   ├── markov_test/                             # Repo gốc tác giả (Zhou et al.)
│   │   ├── markov_test/                         # Module Python gốc
│   │   ├── data/7cityMonth.dat                  # Dữ liệu Temperature
│   │   ├── command.ls                           # Lệnh chạy gốc
│   │   └── README.md
│   └── Thanh_vien_2_Thuc_nghiem/                # Kết quả thực nghiệm TV2
│       ├── Bao_cao_Tong_hop_Thanh_vien_2.md     # Báo cáo chi tiết 4 giai đoạn
│       ├── data/                                # 4 file .npy dữ liệu mẫu
│       ├── figures/                             # 4 file .png hình ảnh minh họa
│       ├── kaggle/                              # Code chạy trên Kaggle (TF 2.x)
│       │   ├── markov_test_kaggle.py            # Module chính (self-contained)
│       │   ├── run_all_stages_kaggle.py         # Script chạy toàn bộ
│       │   └── kaggle_markov_test_tv2.ipynb     # Notebook Kaggle
│       └── scripts/                             # Scripts hỗ trợ
│           ├── test_local_pipeline.py           # Verify toán học & pipeline
│           ├── prepare_datasets_and_figures.py  # Tạo dữ liệu & hình ảnh
│           ├── build_report_docx.py             # Tự động tạo báo cáo DOCX
│           └── watch_makeup_kernels.py          # Theo dõi Kaggle kernels
└── Thanh_vien_3_Domain_moi/                     # Thành viên 3: Domain mới
    ├── README.md                                # Hướng dẫn chi tiết cho TV3
    ├── Data_Sourcing/                           # (TV3 tạo) Tìm & tiền xử lý dữ liệu
    ├── Processed_Data/                          # (TV3 tạo) Dữ liệu sẵn sàng chạy
    ├── Experiments/                             # (TV3 tạo) Chạy kiểm định
    ├── Analysis/                                # (TV3 tạo) Phân tích & so sánh
    └── Final_Report_Section.md                  # (TV3 tạo) Phần kết luận
```

---

## Kết quả chính của Thành viên 2 (đã hoàn thành)

### 1. Kịch bản test bậc 1 gọn nhẹ nhất
- **Dữ liệu:** Temperature (`7cityMonth.dat`, T=540, d=7, đã khử mùa vụ 12 tháng)
- **Pipeline:** `real_cv(config, series)` → `real(config, series)` với `test_lag=1`
- **Kết quả tái lập:** p-value = 0.203 → **Chấp nhận H₀** (khớp paper p = 0.110)

### 2. Minh họa trực quan (Giai đoạn 2)
- **VAR(1)** (Markov bậc 1 đúng): Sai lầm loại I = 4.5% (9/200 seeds)
- **VAR(2)** (Vi phạm Markov bậc 1): Lực kiểm định = 100% (200/200 seeds)
- **Trực giác cốt lõi (Hình 2):** So sánh phân phối sinh từ Xₜ₋₁ và phần dư theo Xₜ₋₂

### 3. Tái lập 2 kịch bản paper (Giai đoạn 3)

| Kịch bản | Kích thước | k_fwd/k_bwd | S_hat / c_alpha | p-value | Kết luận |
|----------|------------|-------------|-----------------|---------|----------|
| Temperature | T=540, d=7 | 7 / 7 | 3.4051 / 3.6793 | **0.203** | Chấp nhận H₀ |
| Model 1 VAR(3) | T=500, d=3 | 3 / 3 | 3.3048 / 3.1613 | **0.024** | Bác bỏ H₀ |

### 4. Module sẵn sàng cho Thành viên 3
File: `Thanh_vien_2_Phan_cong/Thanh_vien_2_Thuc_nghiem/kaggle/markov_test_kaggle.py`
- Self-contained, pure TensorFlow 2.x (@tf.function, float64)
- Không phụ thuộc `tensorflow_probability` hay Keras version cụ thể
- Đã verify toán học tuyệt đối (< 1e-10) so với repo gốc `_core_test_fun.py`

---

## Hướng dẫn chạy thử nghiệm (cho Thành viên 3)

### Yêu cầu môi trường
- **Khuyến nghị:** Kaggle CPU Kernel (TensorFlow 2.21.0+)
- **Local:** Python 3.8+, TensorFlow 2.x, NumPy, SciPy

### Chạy nhanh trên Kaggle
1. Upload `markov_test_kaggle.py` và dữ liệu `.npy` lên Kaggle Dataset
2. Tạo Notebook, add dataset, enable GPU/CPU
3. Chạy:

```python
import numpy as np
from markov_test_kaggle import MarkovTestConfig, run_real_cv, run_real_test

# Load dữ liệu domain mới (shape T, d)
series = np.load("/kaggle/input/your-data/domain_new_data.npy")

# Cấu hình chuẩn paper
config = MarkovTestConfig(n_obs=series.shape[0], x_dims=series.shape[1])

# Bước 1: Cross-validation chọn G
k_fwd, k_bwd = run_real_cv(config, series)
print(f"CV chọn: k_forward={k_fwd}, k_backward={k_bwd}")

# Bước 2: Chạy test đầy đủ
config.k_forward = k_fwd
config.k_backward = k_bwd
result = run_real_test(config, series)

print(f"p-value: {result['p_value']}")
print(f"S_hat: {result['s_hat']:.4f}, c_alpha: {result['c_alpha']:.4f}")
print(f"Bác bỏ H₀ (α=0.05): {result['reject_h0']}")
```

---

## Lộ trình 4 Giai đoạn

| Giai đoạn | Thời gian | Thành viên 1 | Thành viên 2 | Thành viên 3 |
|-----------|-----------|--------------|--------------|--------------|
| **1** | Tuần 1 | Tóm tắt video | Chốt scope, đọc paper/repo | Tìm domain, tiền xử lý dữ liệu |
| **2** | Tuần 2 | Ví dụ minh họa Markov/filtering | Ví dụ VAR(1) vs VAR(2), 200 seeds | Chạy test trên domain mới |
| **3** | Tuần 3 | Diễn giải Generative Model | Cài đặt, chạy paper gốc, xuất p-value | Phân tích kết quả domain mới |
| **4** | Tuần 4 | Biên tập, hoàn thiện tiểu luận | Ghi nhận kết quả, bàn giao | Viết phần kết luận so sánh |

---

## Tài liệu tham chiếu chính

1. **Paper gốc:** Zhou et al. (2023) - JRSSB
2. **Repo gốc:** https://github.com/yunzhe-zhou/markov_test
3. **Báo cáo chi tiết TV2:** `Thanh_vien_2_Phan_cong/Thanh_vien_2_Thuc_nghiem/Bao_cao_Tong_hop_Thanh_vien_2.md`
4. **Tài liệu gộp song ngữ:** `Thanh_vien_2_Phan_cong/Zhou_2023_Phạm_vi_Thành_viên_2_Hợp_nhất.md`

---

## License

Dự án học thuật cho môn DS101. Paper gốc và code gốc thuộc về Zhou et al. (2023).