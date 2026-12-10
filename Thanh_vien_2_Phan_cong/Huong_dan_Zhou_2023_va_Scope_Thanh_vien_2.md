# Hướng dẫn đọc bài báo, phân tích Repo `markov_test` & Scope Thành viên 2 (Zhou et al., 2023)

> Tài liệu đối chiếu lý thuyết chi tiết (song ngữ Anh - Việt): xem [Noi_dung_trong_tam_Zhou_2023_Song_Ngu.md](./Noi_dung_trong_tam_Zhou_2023_Song_Ngu.md).
> Mã nguồn gốc đã có sẵn trong workspace tại thư mục [`markov_test/`](./markov_test/).

---

## 1. Các phần cần đọc trọng tâm trong Bài báo (Zhou et al., 2023)

Để chốt scope phần kiểm định tính chất Markov bằng mô hình sinh có điều kiện và nắm vững bản chất thuật toán, cần tập trung vào các phần sau:

### Abstract & Section 1 (Introduction)
- **Nội dung chính:** Bối cảnh bài toán - tại sao giả thiết Markov bậc 1 rất quan trọng trong phân tích chuỗi thời gian, và tại sao kiểm định giả thiết này trên dữ liệu đa chiều lại khó khăn đối với các phương pháp phi tham số cổ điển (như Kernel Smoothers / LPR gặp *"lời nguyền chiều"* - curse of dimensionality).
- **Điểm cần nắm:** Động lực sử dụng *Deep Conditional Generative Models* (cụ thể là mạng *Mixture Density Networks - MDNs*) để xấp xỉ phân phối có điều kiện nhiều chiều.

### Section 2.1 (Hypotheses)
- **Nội dung chính:** Phát biểu toán học của bài toán kiểm định giả thuyết:
  - $H_0$: Chuỗi thời gian thỏa mãn tính chất Markov bậc 1 ($X_{t+1} \perp I_t \mid X_t$, tức tương lai $X_{t+1}$ độc lập với lịch sử quá khứ khi đã biết hiện tại $X_t$).
  - $H_A$: Chuỗi thời gian vi phạm tính chất Markov bậc 1.
- **Điểm cần nắm:** Cách chuyển điều kiện độc lập có điều kiện sang biểu diễn hàm đặc trưng có điều kiện (CCF).

### Section 2.2 (Doubly Robust Test Statistic)
- **Nội dung chính:** Ý tưởng cốt lõi của thống kê kiểm định Song trùng bền vững (*Doubly Robust*).
- **Điểm cần nắm:** Tác giả kết hợp hai hàm đặc trưng có điều kiện ước lượng là **Forward CCF** ($\hat{\phi}$) và **Backward CCF** ($\hat{\psi}$), được tính thông qua hai mô hình sinh điều kiện **Forward Generator** và **Backward Generator**. Cấu trúc tích chập phần dư này giúp sai số thiên vị (*bias*) đạt tốc độ hội tụ tham số nhanh hơn tốc độ ước lượng của từng mạng nơ-ron đơn lẻ.

### Section 3.1 (Mixture Density Networks - MDN)
- **Nội dung chính:** Cấu trúc mạng MDN (kết hợp mạng nơ-ron sâu DNN và mô hình hỗn hợp Gaussian GMM) kết hợp quy tắc dây chuyền xác suất (*chain rule*) để ước lượng phân phối có điều kiện $f(y \mid x)$ cho dữ liệu đa chiều.

### Section 3.2, Section 3.3 & Algorithm 1 (Testing Procedure & Order Determination)
- **Nội dung chính:** Quy trình 5 bước của thuật toán kiểm định tại bậc $k$ (với $k=1$ là kiểm định Markov bậc 1; nối tiếp $k=1, 2, \dots$ ở Section 3.3 để xác định bậc Markov):
  1. **Step 1 (Sample splitting):** Chia chuỗi thời gian thành $L$ đoạn không giao nhau (*nonoverlapping chunks*) $I(\ell)$ và xây dựng tập huấn luyện tích lũy $\bar{I}(\ell) = \bigcup_{j=1}^{\ell} I(j)$ (*cross-fitting*).
  2. **Step 2 (Conditional Generators & Sampling):** Huấn luyện các bộ sinh tiến/lùi bằng MDN trên $\bar{I}(\ell)$, sinh $M$ mẫu quan sát $d$ chiều tại mỗi điểm điều kiện của chunk kiểm định kế tiếp để ước lượng CCF $\hat{\phi}$ và $\hat{\psi}$.
  3. **Step 3 (Test Statistic):** Tính giá trị thống kê kiểm định song trùng bền vững $\hat{S}$.
  4. **Step 4 (Critical Value via Bootstrap):** Tính giá trị tới hạn $\hat{c}_\alpha$ bằng thuật toán *High-dimensional Multiplier Bootstrap*.
  5. **Step 5 (Decision):** Bác bỏ $H_0$ tại mức ý nghĩa $\alpha$ nếu $\hat{S} > \hat{c}_\alpha$.

### Section 5 (Simulations) & Section 6 (Real Data Applications)
- **Nội dung chính:** Cách thiết kế thực nghiệm mô phỏng (VAR, Threshold, Multivariate ARCH) và dữ liệu thực tế (Temperature $d=7$, Beijing PM2.5 $d=74$, OhioT1DM Diabetes $N=6$) cùng cách trình bày bảng tỷ lệ bác bỏ và $p$-value.

---

## 2. Phân tích Input / Processing / Output: Đối chiếu Bài báo vs. Repo Code Gốc (`markov_test`)

Để tránh nhầm lẫn giữa mô tả toán học trong bài báo và API thực thi trong mã nguồn, phần này tách rõ 2 lớp: **(A) Chuẩn Bài báo** và **(B) Thực tế trong Repo Code gốc**.

```text
[LỚP BÀI BÁO - Algorithm 1]
  Input:  {X_t}_{t=1}^T (dim d), L, B, Q, M, G (qua CV), alpha
    │
    ▼
  1. Chia L chunks không giao nhau I(l); tập train tích lũy \bar{I}(l)
  2. Train Forward/Backward MDN -> sinh M bản sao d-chiều tại mỗi x -> ước lượng CCF (\hat{\phi}, \hat{\psi})
  3. Tính Doubly Robust Statistic \hat{S}
  4. High-dimensional Multiplier Bootstrap -> ngưỡng tới hạn \hat{c}_alpha
    │
    ▼
  Output: \hat{S}, \hat{c}_alpha, kết luận (Bác bỏ H0 nếu \hat{S} > \hat{c}_alpha); chọn bậc k nếu chạy nối tiếp

────────────────────────────────────────────────────────────────────────────────────────

[LỚP REPO CODE GỐC - markov_test/]
  Input:  series [T, d] (REAL.py) hoặc data list len-N [X, A] (_core_test_fun.py / mdn_real3_run_cv.py)
          + config (test_lag, L, B, M, Q, lr, num_h/h1..h6, n_iter/n1..n6, cv_numk=[1,3,5,7])
    │
    ▼
  1. real_cv() / simulate_cv(): Cross-validation chọn số thành phần hỗn hợp G (k_forward, k_backward)
  2. real() / simulate(): Chia L chunks độ dài K = int(T/L), train từng chiều 1..d qua MDN_learning1/2
     (Dense + tfp.distributions.MixtureSameFamily + tf.GradientTape + Adam)
  3. Sinh M mẫu từ gm.sample(...), tính \hat{\phi}, \hat{\psi}, Sigma_q(lam), S = S_hat(...)
  4. bootstrap_p_value(..., rep_times=1000, test_stat=S)
    │
    ▼
  Output: Chỉ trả về pValues (không trả \hat{S}, \hat{c}_alpha; alpha chỉ dùng ở ngoài hàm nếu chạy selectOrder/rej_rate)
```

### 2.1. Chuẩn Bài báo (Algorithm 1, Section 3.2 - 3.3, Section 5 - 6)

- **Input (Đầu vào):**
  - Dữ liệu chuỗi thời gian $\{X_t\}_{t=1,\dots,T}$ với $X_t \in \mathbb{R}^d$. Khi kiểm định bậc Markov $k$ ở Section 3.3, chuỗi được ghép trễ thành $X_t^{(k)} = (X_t^\top, \dots, X_{t+k-1}^\top)^\top$. Với dữ liệu có $N$ chuỗi lặp (như OhioT1DM $N=6$ bệnh nhân trong Section 6), bài báo thực hiện chia ngẫu nhiên theo $N$ chuỗi thành các chunks.
  - Tham số đầu vào liệt kê ở Algorithm 1:
    - $L$: Số chunks dữ liệu (Section 5 dùng $L = 3$).
    - $B$: Số cặp vector ngẫu nhiên chiếu không gian (Section 5 dùng $B = 1000$).
    - $Q$: Độ trễ tối đa xét trong thống kê kiểm định (Section 5 dùng $Q = 10$).
    - $M$: Số mẫu sinh ra từ mỗi bộ sinh cho mỗi điểm điều kiện (Section 5 dùng $M = 100$).
  - Tham số bổ sung trong Section 3.2 & Step 4-5:
    - $G$: Số thành phần hỗn hợp Gaussian trong MDN, được chọn bằng Cross-Validation.
    - $\alpha$: Mức ý nghĩa dùng để tính $\hat{c}_\alpha$ ở Step 4 và ra quyết định ở Step 5 (Section 5 dùng $\alpha = 0.05$).
- **Processing (Xử lý):**
  - Chia dữ liệu thành $L$ chunks **không giao nhau** (*nonoverlapping chunks*) $I(\ell)$ và dùng phần dữ liệu tích lũy $\bar{I}(\ell) = \bigcup_{j=1}^{\ell} I(j)$ để huấn luyện dần theo thời gian (*cross-fitting*), không phải các khối độc lập rời rạc.
  - Huấn luyện đồng thời Forward Generator và Backward Generator bằng mạng MDN (1 tầng ẩn với $U$ nút, chọn $U=20$ hoặc $40$, tối ưu bằng Adam).
  - Với mỗi điểm điều kiện trong chunk đánh giá, sinh **$M$ bản sao quan sát $d$ chiều** (*$M$ copies of $d$-dimensional time series observations*) để ước lượng $\hat{\phi}$ và $\hat{\psi}$ (không phải sinh $M$ chuỗi thời gian dài độc lập).
  - Tính thống kê $\hat{S}$ và chạy *High-dimensional Multiplier Bootstrap* để lấy ngưỡng $\hat{c}_\alpha$.
- **Output (Đầu ra):**
  - Giá trị thống kê kiểm định $\hat{S}$.
  - Giá trị tới hạn $\hat{c}_\alpha$.
  - Kết luận: Bác bỏ $H_0$ nếu $\hat{S} > \hat{c}_\alpha$; ngược lại không bác bỏ $H_0$.
  - Nếu chạy kiểm định tuần tự theo Section 3.3 với $k = 1, 2, \dots$: ước lượng bậc Markov là số nguyên $k$ đầu tiên mà phép kiểm định không bác bỏ $H_0$.

### 2.2. Thực tế trong Repo Code gốc (`Tiểu luận/markov_test/`)

Repo chứa hai nhánh hàm chính phục vụ hai bối cảnh khác nhau:
1. **Nhánh MDN (trọng tâm bài báo Zhou et al., 2023):** gồm `markov_test/REAL.py`, `markov_test/MDN_VAR_CV.py`, `markov_test/MDN_SHRED_CV.py`, `markov_test/MDN_MARCH_CV.py`, được gọi từ các script `mdn_*_run_cv.py`.
2. **Nhánh QRF / MDP đa quỹ đạo (kế thừa từ bài toán MDP trước đó):** gồm `markov_test/_core_test_fun.py` (hàm `test` và `selectOrder`).

Chi tiết I/O và Processing trong code thực tế như sau:

- **Input (Đầu vào):**
  - **Dữ liệu chuỗi thời gian:**
    - Trong `REAL.py` (`real_cv(config, series)`, `real(config, series)`): `series` là mảng NumPy 2D có shape `(T, d)` (ví dụ trong `mdn_real1_run_cv.py`, file `data/7cityMonth.dat` có shape `(540, 7)`).
    - Trong `MDN_VAR_CV.py` / `MDN_SHRED_CV.py` / `MDN_MARCH_CV.py` (`simulate_cv(seed, config)`, `simulate(seed, config)`): không truyền `series` từ ngoài mà tự sinh dữ liệu mô phỏng bên trong theo `seed` và `config`.
    - Trong `mdn_real3_run_cv.py` (dữ liệu đa bệnh nhân OhioT1DM $N=6, T=1100$) và `_core_test_fun.py` (`test(data, ...)`): đầu vào `data` là một **Python `list` độ dài `N`**, mỗi phần tử là cặp mảng 2D `[X, A]` (`(T, d_x)` và `(T, d_a)`), **không phải** mảng NumPy 3D `[N, T, d]`.
  - **Cấu hình & Siêu tham số trong `config` (`Setting`) của các script `mdn_*_run_cv.py`:**
    - `test_lag`: Bậc Markov $k$ đang kiểm định dưới $H_0$ (mặc định CLI trong `mdn_var_run_cv.py` là `3`; `mdn_real1_run_cv.py` và `mdn_real3_run_cv.py` chạy vòng lặp `test_lag = 1..12`; `command.ls` chạy `1..5` cho mô phỏng).
    - `L`: Số chunks cross-fitting (mặc định `3`).
    - `B`: Số vector ngẫu nhiên chuẩn tắc chiếu không gian trong `uv` (mặc định `1000` ở `mdn_*_run_cv.py`; lưu ý hàm `test()` trong `_core_test_fun.py` mặc định `B=200`).
    - `M`: Số mẫu lấy từ phân phối hỗn hợp của MDN (mặc định `100`).
    - `Q`: Số trễ tối đa trong thống kê kiểm định (mặc định `10`).
    - `lr`: Tốc độ học Adam (mặc định `0.005`).
    - `num_h` (`h1..h6`): Số nút tầng ẩn MDN (mặc định `20` ở `mdn_var_run_cv.py`; `40` ở `mdn_real1_run_cv.py` và `mdn_real3_run_cv.py`; trong `command.ls` truyền `20` cho VAR/Threshold và `40` cho MARCH/Real 1-3).
    - `n_iter` (`n1..n6`): Số vòng lặp cập nhật gradient (mặc định `6000`).
    - `cv_numk`: Danh sách số thành phần Gaussian ứng viên cho Cross-Validation chọn $G$ (mặc định `[1, 3, 5, 7]`, kết quả gán vào `k1..k3` cho Forward và `k4..k6` cho Backward).
    - `T`, `x_dims`: Độ dài chuỗi $T$ và số chiều biến trạng thái $d$.
    - **Lưu ý về `alpha`:** Các hàm `real()`, `simulate()` và `test()` **không nhận tham số `alpha`**. Chỉ có `selectOrder(..., alpha=0.01, K=10)` trong `_core_test_fun.py` (cho QRF/MDP) và `rej_rate(p_values, alphas)` trong `_utility.py` mới nhận `alpha`.

- **Processing (Xử lý nội bộ trong `REAL.py` / `MDN_*_CV.py`):**
  - Chia dữ liệu thành `L` chunks độ dài `K = int(T / L)` không giao nhau; vòng lặp `for n in range(L - 1)` huấn luyện trên phần tích lũy độ dài `(n + 1) * K` và lấy chunk kế tiếp độ dài `K` để sinh mẫu đánh giá CCF.
  - **Không dùng `model.fit()` thuần Keras:** Hàm `MDN_learning1` (cho chiều thứ 1) và `MDN_learning2` (cho các chiều $2 \dots d$, điều kiện hóa tuần tự lên các chiều trước theo quy tắc dây chuyền) xây bằng `tf.keras.layers.Dense`, `tensorflow_probability` (`tfd.MixtureSameFamily(Categorical, Normal)`), và tự viết bước tối ưu với `tf.GradientTape`, `tf.clip_by_global_norm(..., clip_norm=1.0)`, `tf.keras.optimizers.Adam`.
  - Sinh `M` mẫu từ `gm.sample(...)`, tính CCF ước lượng `phi_R, psi_R, phi_I, psi_I` và CCF quan sát `c_X, s_X, c_XA, s_XA`.
  - Tính ma trận hiệp phương sai `Sigma_q_s = Sigma_q(lam)` và thống kê `S = S_hat(...)`, sau đó gọi `bootstrap_p_value(Sigma_q_s, rep_times=1000, test_stat=S)`.
  - Trong `mdn_real3_run_cv.py` (OhioT1DM), các biến có nhiều giá trị 0 được mô hình hóa bằng hồi quy Logistic (`sklearn.linear_model.LogisticRegression`) kết hợp MDN cho biến liên tục.

- **Output (Đầu ra):**
  - Các hàm `real(config, series)`, `simulate(seed, config)` và `test(...)` **chỉ trả về duy nhất `pValues`** (giá trị `p`-value cho `test_lag` hiện tại). Các đại lượng `S` và ngưỡng bootstrap chỉ tồn tại nội bộ để tính `pValues`, không được trả ra ngoài.
  - Để có bảng $p$-value theo nhiều bậc $k$:
    - Với MDN (`mdn_real1_run_cv.py`, `mdn_real3_run_cv.py`): vòng lặp ngoài chạy `real()` với `test_lag = 1..12` và lưu danh sách `pvalue_ls` thành file `.npy` trong `result/`.
    - Với QRF (`_core_test_fun.py` -> `selectOrder`): tự lặp `k = 1..K`, gọi `test()` và dừng lại ngay khi `p_value > alpha`, trả về danh sách `p_values`.

---

## 3. Scope chốt ngắn gọn & Lộ trình 4 Giai đoạn cho Thành viên 2 (Phân công nhóm 3 người)

Theo bảng phân công mới trong [THỐNG KÊ XÁC SUẤT CHUYÊN SÂU - TIỂU LUẬN.md](./TH%E1%BB%90NG%20K%C3%8A%20X%C3%81C%20SU%E1%BA%A4T%20CHUY%C3%8AN%20S%C3%82U%20-%20TI%E1%BB%82U%20LU%E1%BA%ACN.md), nhóm chia làm 3 vai trò: **Người 1** (Lý thuyết tinh gọn & Ví dụ trực quan), **Người 2** (Chốt Scope & Repro Code Paper gốc), và **Người 3** (Domain mới & Đối chiếu kết quả — dùng lại pipeline do Người 2 cấu hình).

### 3.1. Chốt 1 kịch bản test bậc 1 gọn nhẹ nhất (Giai đoạn 1 & 3)
- **Kịch bản được chọn:** Kiểm định Markov bậc 1 (`config.test_lag = 1`) trên dữ liệu thật **Temperature** (`data/7cityMonth.dat`, shape `(540, 7)`, đã khử mùa vụ 12 tháng như trong `mdn_real1_run_cv.py`) bằng cặp hàm `real_cv(config, series)` $\to$ `real(config, series)` trong [`markov_test/REAL.py`](./markov_test/markov_test/REAL.py).
- **Lý do gọn nhẹ nhất:** Chạy đúng 1 lần cho `test_lag = 1` (không chạy vòng lặp `1..12`, không chạy 500 lần lặp mô phỏng), dữ liệu đã có sẵn trong repo, và dùng trực tiếp giao diện mảng 2D `(T, d)` để **Người 3** tái sử dụng nguyên vẹn pipeline cho domain mới.

### 3.2. Lộ trình 4 Giai đoạn của Người 2
- **Giai đoạn 1 (Chốt Scope & Kịch bản):** Đọc lướt paper và repo [`Tiểu luận/markov_test/`](./markov_test/), khóa phạm vi vào kiểm định Markov bậc 1 bằng mô hình sinh MDN (bỏ qua định lý và thuật toán chọn bậc $k > 1$) và chốt kịch bản `REAL.py` + `data/7cityMonth.dat` (`test_lag = 1`).
- **Giai đoạn 2 (Ví dụ trực quan kiểm định):** Tạo 1 ví dụ mô phỏng so sánh 2 chuỗi: 1 chuỗi chuẩn Markov bậc 1 vs. 1 chuỗi vi phạm (có trễ bậc 2, phụ thuộc $X_{t-2}$) để minh họa trực giác *"sinh mẫu từ hiện tại $X_t$ rồi đối chiếu phân phối với thực tế"*.
- **Giai đoạn 3 (Thiết lập môi trường & Repro Paper gốc):**
  - Sử dụng mã nguồn có sẵn tại [`Tiểu luận/markov_test/`](./markov_test/). Yêu cầu thư viện theo [`markov_test/README.md`](./markov_test/README.md): `Python 3.6`, `numpy 1.18.5`, `scipy 1.5.4`, `torch 1.0.0`, `tensorflow 2.1.3`, `scikit-learn 0.23.2`, cùng `tensorflow_probability` và `pandas`.
  - **Khuyến nghị phần cứng:** Theo Section 5 của bài báo, 1 lần lặp mô phỏng mất ~20 phút trên laptop 1 CPU (8GB RAM) vs. ~2 phút trên cụm 12 CPU, nên cần ưu tiên chạy trên **Kaggle** khi cần thử nhiều cấu hình.
  - Chạy thành công kiểm định bậc 1 trên `data/7cityMonth.dat` và xuất `p-value` + biểu đồ minh họa.
- **Giai đoạn 4 (Báo cáo & Giải thích kết quả Paper gốc):** Ghi nhận kết quả chạy paper gốc (đối chiếu với giá trị tham chiếu Table 2 của Temperature ở $k=1$: `0.110`) và giải thích ngắn gọn ý nghĩa thống kê của $p\text{-value}$ ($p\text{-value} > 0{,}05$ $\implies$ chưa đủ cơ sở bác bỏ $H_0$, chuỗi phù hợp giả thiết Markov bậc 1).

### 3.3. Điểm bàn giao cho Người 1 & Người 3
- **Cho Người 1 (Giai đoạn 3):** Tóm tắt trực giác kiểm định độc lập có điều kiện bằng MDN tiến-lùi (tham khảo [Noi_dung_trong_tam_Zhou_2023_Song_Ngu.md](./Noi_dung_trong_tam_Zhou_2023_Song_Ngu.md)) để Người 1 viết phần diễn giải dễ hiểu.
- **Cho Người 3 (Giai đoạn 2-3):** Bàn giao pipeline `real_cv(config, series)` $\to$ `real(config, series)` đã cấu hình sẵn `config.test_lag = 1`, `L=3, B=1000, M=100, Q=10, lr=0.005, num_h=40, n_iter=6000, cv_numk=[1,3,5,7]`. Người 3 chỉ cần tiền xử lý dữ liệu domain mới về đúng mảng NumPy 2D `series` có shape `(T, d)` (cột là biến/đặc trưng, hàng là bước thời gian đã làm sạch/khử mùa vụ nếu có) để chạy kiểm định.
