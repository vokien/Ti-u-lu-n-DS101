# Thành viên 3 (Khương): Domain mới & Đối chiếu kết quả

> Tài liệu này tổng hợp phần thực hiện của Thành viên 3 để Nam và Kiên tiện theo dõi, ghép vào tiểu luận chung.  
> Toàn bộ mã nguồn và kết quả được đặt trong `Thanh_vien_3_Domain_moi/`, không sửa các file trong thư mục của Thành viên 1 và Thành viên 2.

---

## 1. Tóm tắt các giai đoạn đã hoàn thành

| Giai đoạn | Nội dung công việc | Trạng thái | File chính |
| :---: | :--- | :---: | :--- |
| **1** | Chọn domain mới **Cloud / Big Data Telemetry** (`T=600, d=4`, 2 kịch bản có ngưỡng phi tuyến GC/Disk Spill) và sinh dữ liệu sạch | Hoàn tất | `Data_Sourcing/domain_selection.md`<br>`Data_Sourcing/generate_cloud_telemetry.py`<br>`Data_Sourcing/generation_diagnostics.json`<br>`Data_Sourcing/figures/fig1_*.png`, `fig2_*.png` |
| **2** | Tiền xử lý đúng chuẩn đầu vào bài báo: kiểm định dừng **ADF** ($p < 0.001$ trên 8/8 cột), chuẩn hóa **Z-score**, kiểm tra độ ổn định 3 đoạn, xuất `.npy` `float64` | Hoàn tất | `Data_Sourcing/preprocess_and_validate.py`<br>`Processed_Data/preprocessing_report.json`<br>`Processed_Data/cloud_markov1.npy`, `cloud_non_markov.npy`<br>`Data_Sourcing/figures/fig3_*.png` |
| **3** | Chạy kiểm định bậc 1 bằng pipeline **MDN TensorFlow 2.x** của Kiên (`markov_test_kaggle.py`, `n_iter=6000, L=3, B=1000, M=100, Q=10, cv_numk=[1,3,5,7], bootstrap=1000`) trên Google Colab và kiểm tra chéo lõi DR trên máy | Hoàn tất | `Experiments/run_markov_test.py`<br>`Experiments/kaggle_tv3_cloud_telemetry.ipynb`<br>`Experiments/results.json`<br>`Experiments/fig_tv3_mdn_pvalues.png`<br>`Experiments/results_local_core_check.json`<br>`Experiments/fig_tv3_local_core_pvalues.png` |
| **4** | Phân tích kết quả, đối chiếu với bài báo gốc và phần của Kiên, viết tóm tắt phục vụ báo cáo & thuyết trình | Hoàn tất | `Analysis/result_interpretation.md`<br>`Analysis/comparison_with_paper.md`<br>`Final_Report_Section.md` |

---

## 2. Cấu trúc thư mục

```text
Thanh_vien_3_Domain_moi/
├── README.md                                       # Tổng quan phần việc Thành viên 3
├── Final_Report_Section.md                         # Nội dung báo cáo & ghi chú thuyết trình
├── Data_Sourcing/
│   ├── domain_selection.md                         # Lý do chọn domain Cloud Telemetry & thiết kế 2 kịch bản
│   ├── generate_cloud_telemetry.py                 # Bước 1: Sinh 2 bộ CSV sạch (seed=101/102) + kiểm tra sơ bộ
│   ├── preprocess_and_validate.py                  # Bước 2: Kiểm định ADF + Z-score + xuất .npy float64
│   ├── generation_diagnostics.json                 # Số liệu kiểm tra Bước 1
│   ├── raw_data/                                   # Chứa file .csv thô (không đẩy lên Git do .gitignore)
│   └── figures/
│       ├── fig1_cloud_trajectories.png             # Chuỗi thời gian 4 chỉ số Cloud (180 mốc đầu)
│       ├── fig2_cloud_residual_lag2_diagnostics.png# Quan hệ phần dư sau lag-1 với quá khứ t-2
│       └── fig3_preprocessed_distributions.png     # Phân phối 4 biến sau chuẩn hóa Z-score
├── Processed_Data/
│   ├── preprocessing_report.json                   # Kết quả kiểm định ADF + Z-score + 3 chunks
│   ├── cloud_markov1.npy                           # Mảng (600, 4) float64 — H0 đúng (không đẩy lên Git)
│   └── cloud_non_markov.npy                        # Mảng (600, 4) float64 — H0 sai (không đẩy lên Git)
├── Experiments/
│   ├── run_markov_test.py                          # Bước 3: Chạy kiểm định với markov_test_kaggle.py
│   ├── kaggle_tv3_cloud_telemetry.ipynb            # Notebook chạy full TF 2.x MDN trên Colab/Kaggle
│   ├── results.json                                # Kết quả chạy MDN (n_iter=6000) trên Colab
│   ├── fig_tv3_mdn_pvalues.png                     # Biểu đồ p-value từ MDN TF 2.x
│   ├── results_local_core_check.json               # Kết quả chạy kiểm tra lõi DR ở máy
│   └── fig_tv3_local_core_pvalues.png              # Biểu đồ p-value chạy ở máy
└── Analysis/
    ├── result_interpretation.md                    # Diễn giải thống kê & ý nghĩa hệ thống Cloud
    └── comparison_with_paper.md                    # Bảng đối chiếu với bài báo gốc & Thành viên 2
```

> **Lưu ý về `.gitignore`:** Repo cấu hình bỏ qua `*.csv`, `*.npy`, `*.zip`. Khi clone về, chỉ cần chạy lại 2 lệnh Bước 1 và Bước 2 bên dưới (mất khoảng 2 giây) là tạo lại đúng 2 file `.npy` nhờ cố định seed (`101` và `102`).

---

## 3. Tóm tắt kết quả thực nghiệm

### Dữ liệu đầu vào (Bước 1 & 2)
- Kích thước chuẩn: `(600, 4)`, kiểu `float64`, `0 NaN / 0 Inf`, chia đều cho `L = 3` đoạn (200 mốc/đoạn).
- Kiểm định dừng ADF (ngưỡng tới hạn 1% MacKinnon = `-3.4413`):
  - `cloud_markov1`: `-11.94`, `-10.94`, `-13.02`, `-10.26` (đều dừng với $p < 0.001$).
  - `cloud_non_markov`: `-23.74`, `-25.44`, `-15.73`, `-27.24` (đều dừng với $p < 0.001$).

### Kết quả kiểm định Markov bậc 1 — TF 2.x MDN (`n_iter=6000, L=3, B=1000, M=100, Q=10, bootstrap=1000`)

| Kịch bản | Phương pháp | $k_{\text{fwd}} / k_{\text{bwd}}$ | $\hat{S}$ | $\hat{c}_{0.05}$ | $p$-value | Kết luận ($\alpha=0.05$) | Đúng kỳ vọng |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **`Cloud_Markov1_Stateless`** | **TF 2.x MDN (Colab)** | `3 / 5` | **`2.6716`** | **`3.3538`** | **`0.8590`** | **Chấp nhận $H_0$** | Đúng |
| **`Cloud_NonMarkov_GCSpill`** | **TF 2.x MDN (Colab)** | `7 / 7` | **`5.9009`** | **`3.3574`** | **`0.0000`** | **Bác bỏ $H_0$** | Đúng |
| *(Kiểm tra thêm ở máy)* `Cloud_Markov1` | Lõi DR (Linear / MLP) | — | `2.55 / 2.44` | `2.92 / 2.95` | `0.449 / 0.700` | Chấp nhận $H_0$ | Đúng |
| *(Kiểm tra thêm ở máy)* `Cloud_NonMarkov` | Lõi DR (Linear / MLP) | — | `5.91 / 5.84` | `3.05 / 3.05` | `0.000 / 0.000` | Bác bỏ $H_0$ | Đúng |

---

## 4. Hướng dẫn chạy lại

### A. Chạy trên máy (WSL — sinh dữ liệu và kiểm tra lõi thống kê, chưa dùng TensorFlow)
```bash
source ~/ml-env/bin/activate
python Thanh_vien_3_Domain_moi/Data_Sourcing/generate_cloud_telemetry.py
python Thanh_vien_3_Domain_moi/Data_Sourcing/preprocess_and_validate.py
python Thanh_vien_3_Domain_moi/Experiments/run_markov_test.py --mode core-check
```

### B. Chạy đầy đủ với TensorFlow 2.x MDN (`n_iter=6000`) trên Google Colab / Kaggle
1. Mở file `Thanh_vien_3_Domain_moi/Experiments/kaggle_tv3_cloud_telemetry.ipynb` trên Google Colab hoặc Kaggle.
2. Bấm **Runtime → Run all** (notebook tự clone repo, chạy Bước 1 & Bước 2 để tạo 2 file `.npy`, chạy kiểm định MDN và nén kết quả thành `results_tv3_mdn.zip`).
