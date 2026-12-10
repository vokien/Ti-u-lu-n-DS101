# Tieu Luan DS101: Thong ke va Xac suat chuyen sau - Kiem dinh tinh chat Markov

## Tong quan du an

Day la repository cho tieu luan mon **DS101 Thong ke va Xac suat chuyen sau**, thuc hien lai va mo rong paper:

> **Zhou, Y., Shi, C., Li, L., & Yao, Q. (2023).** *Testing for the Markov Property in Time Series via Deep Conditional Generative Learning*. JRSSB, 85(4), 1204-1222.

**Paper:** https://academic.oup.com/jrsssb/article/85/4/1204/7206744  
**Video tham chieu:** https://www.youtube.com/watch?v=c2-QsPyT-FQ

---

## Phan cong nhom (3 thanh vien)

| Thanh vien | Vai tro | Thu muc |
|------------|---------|---------|
| **Thanh vien 1** | Ly thuyet tinh gon & Vi du truc quan | Thanh_vien_1_Ly_thuyet_Vi_du/ |
| **Thanh vien 2** | Chot Scope & Tai lap Code Paper goc | Thanh_vien_2_Phan_cong/ |
| **Thanh vien 3** | Domain moi & Doi chieu ket qua | Thanh_vien_3_Domain_moi/ |

---

## Cau truc Repository

DS101_Thesis/
├── README.md                                    # File nay
├── .gitignore
├── Thanh_vien_1_Ly_thuyet_Vi_du/                # Thanh vien 1: Ly thuyet & Vi du
│   ├── README.md                                # Huong dan chi tiet cho TV1
│   ├── Video_Summary.md                         # (TV1 tao) Tom tat video
│   ├── Visual_Examples/                         # (TV1 tao) Code vi du minh hoa
│   ├── Generative_Model_Explainer.md            # (TV1 tao) Dien giai MDN tien-lui
│   └── Thieu_Luan_Final/                        # (TV1 tao) Ban hoan chinh tieu luan
├── Thanh_vien_2_Phan_cong/                      # Thanh vien 2: Scope & Repro Paper
│   ├── README.md                                # (Tu dong tu bao cao)
│   ├── THONG KE XAC SUAT CHUYEN SAU - TIEU LUAN.md  # Phan cong goc
│   ├── Huong_dan_Zhou_2023_va_Scope_Thanh_vien_2.md  # Phan tich paper vs code
│   ├── Noi_dung_trong_tam_Zhou_2023_Song_Ngu.md      # Tai lieu doi chieu song ngu
│   ├── Testing for the Markov property...pdf    # Paper goc
│   ├── markov_test/                             # Repo goc cua tac gia (Zhou et al.)
│   │   ├── markov_test/                         # Module Python goc
│   │   ├── data/7cityMonth.dat                  # Du lieu Temperature
│   │   ├── command.ls                           # Lenh chay goc
│   │   └── README.md
│   └── Thanh_vien_2_Thuc_nghiem/                # Ket qua thuc nghiem TV2
│       ├── Bao_cao_Tong_hop_Thanh_vien_2.md     # Bao cao chi tiet 4 giai doan
│       ├── data/                                # 4 file .npy du lieu mau
│       ├── figures/                             # 4 file .png hinh anh minh hoa
│       ├── kaggle/                              # Code chay tren Kaggle (TF 2.x)
│       │   ├── markov_test_kaggle.py            # Module chinh (self-contained)
│       │   ├── run_all_stages_kaggle.py         # Script chay toan bo
│       │   └── kaggle_markov_test_tv2.ipynb     # Notebook Kaggle
│       └── scripts/                             # Scripts ho tro
│           ├── test_local_pipeline.py           # Verify toan hoc & pipeline
│           ├── prepare_datasets_and_figures.py  # Tao du lieu & hinh anh
│           ├── build_report_docx.py             # Tu dong tao bao cao DOCX
│           └── watch_makeup_kernels.py          # Theo doi Kaggle kernels
└── Thanh_vien_3_Domain_moi/                     # Thanh vien 3: Domain moi
    ├── README.md                                # Huong dan chi tiet cho TV3
    ├── Data_Sourcing/                           # (TV3 tao) Tim & tien xu ly du lieu
    ├── Processed_Data/                          # (TV3 tao) Du lieu san sang chay
    ├── Experiments/                             # (TV3 tao) Chay kiem dinh
    ├── Analysis/                                # (TV3 tao) Phan tich & so sanh
    └── Final_Report_Section.md                  # (TV3 tao) Phan ket luan

---

## Ket qua chinh cua Thanh vien 2 (da hoan thanh)

### 1. Kich ban test bac 1 gon nhe nhat
- **Du lieu:** Temperature (7cityMonth.dat, T=540, d=7, da khu mua vu 12 thang)
- **Pipeline:** eal_cv(config, series) -> eal(config, series) voi 	est_lag=1
- **Ket qua tai lap:** p-value = 0.203 -> **Chap nhan H0** (khop paper p = 0.110)

### 2. Minh hoa truc quan (Giai doan 2)
- **VAR(1)** (Markov bac 1 dung): Sai lam loai I = 4.5% (9/200 seeds)
- **VAR(2)** (Vi pham Markov bac 1): Luc kiem dinh = 100% (200/200 seeds)
- **Truc giac cot lo (Hinh 2):** So sanh phan phoi sinh tu X_{t-1} va phan du theo X_{t-2}

### 3. Tai lap 2 kich ban paper (Giai doan 3)
| Kich ban | Kich thuoc | k_fwd/k_bwd | S_hat / c_alpha | p-value | Ket luan |
|----------|------------|-------------|-----------------|---------|----------|
| Temperature | T=540, d=7 | 7 / 7 | 3.4051 / 3.6793 | **0.203** | Chap nhan H0 |
| Model 1 VAR(3) | T=500, d=3 | 3 / 3 | 3.3048 / 3.1613 | **0.024** | Bac bo H0 |

### 4. Module san sang cho Thanh vien 3
File: Thanh_vien_2_Phan_cong/Thanh_vien_2_Thuc_nghiem/kaggle/markov_test_kaggle.py
- Self-contained, pure TensorFlow 2.x (@tf.function, float64)
- Khong phu thuoc 	ensorflow_probability hay Keras version cu the
- Da verify toan hoc tuyet doi (< 1e-10) so voi repo goc _core_test_fun.py

---

## Huong dan chay thu nghiem (cho Thanh vien 3)

### Yeu cau moi truong
- **Khuyen nghi:** Kaggle CPU Kernel (TensorFlow 2.21.0+)
- **Local:** Python 3.8+, TensorFlow 2.x, NumPy, SciPy

### Chay nhanh tren Kaggle
1. Upload markov_test_kaggle.py va du lieu .npy len Kaggle Dataset
2. Tao Notebook, add dataset, enable GPU/CPU
3. Chay:

`python
import numpy as np
from markov_test_kaggle import MarkovTestConfig, run_real_cv, run_real_test

# Load du lieu domain moi (shape T, d)
series = np.load("/kaggle/input/your-data/domain_new_data.npy")

# Cau hinh chuan paper
config = MarkovTestConfig(n_obs=series.shape[0], x_dims=series.shape[1])

# Buoc 1: Cross-validation chon G
k_fwd, k_bwd = run_real_cv(config, series)
print(f"CV chon: k_forward={k_fwd}, k_backward={k_bwd}")

# Buoc 2: Chay test day du
config.k_forward = k_fwd
config.k_backward = k_bwd
result = run_real_test(config, series)

print(f"p-value: {result['p_value']}")
print(f"S_hat: {result['s_hat']:.4f}, c_alpha: {result['c_alpha']:.4f}")
print(f"Bac bo H0 (alpha=0.05): {result['reject_h0']}")
`

---

## Lo trinh 4 Giai doan

| Giai doan | Thoi gian | Thanh vien 1 | Thanh vien 2 | Thanh vien 3 |
|-----------|-----------|--------------|--------------|--------------|
| **1** | Tuan 1 | Tom tat video | Chot scope, doc paper/repo | Tim domain, tien xu ly du lieu |
| **2** | Tuan 2 | Vi du minh hoa Markov/filtering | Vi du VAR(1) vs VAR(2), 200 seeds | Chay test tren domain moi |
| **3** | Tuan 3 | Dien giai Generative Model | Cai dat, chay paper goc, xuat p-value | Phan tich ket qua domain moi |
| **4** | Tuan 4 | Bien tap, hoan thien tieu luan | Ghi nhan ket qua, ban giao | Viet phan ket luan so sanh |

---

## Tai lieu tham chieu chinh

1. **Paper goc:** Zhou et al. (2023) - JRSSB
2. **Repo goc:** https://github.com/yunzhe-zhou/markov_test
3. **Bao cao chi tiet TV2:** Thanh_vien_2_Phan_cong/Thanh_vien_2_Thuc_nghiem/Bao_cao_Tong_hop_Thanh_vien_2.md
4. **Phan tich song ngu:** Thanh_vien_2_Phan_cong/Noi_dung_trong_tam_Zhou_2023_Song_Ngu.md
5. **Huong dan Scope:** Thanh_vien_2_Phan_cong/Huong_dan_Zhou_2023_va_Scope_Thanh_vien_2.md

---

## License

Du an hoc thuoc cho mon DS101. Paper goc va code goc thuoc ve Zhou et al. (2023).
