# Zhou et al. (2023) — Nội dung bài báo Song ngữ Việt-Anh cho Phạm vi Thành viên 2
## "Testing for the Markov Property in Time Series via Deep Conditional Generative Learning"
### JRSSB, Vol. 85, No. 4, pp. 1204-1222

> **Phạm vi Thành viên 2 (Member 2's Scope):** Tập trung vào **kiểm định Markov bậc 1 bằng mô hình sinh sâu (MDN)**, chọn **1 kịch bản test nhẹ nhất** (`REAL.py` trên `data/7cityMonth.dat`), chuẩn hóa pipeline đầu vào `(T, d)` để **Thành viên 3 (Member 3)** tái sử dụng cho domain mới. **Loại bỏ hoàn toàn các định lý, chứng minh hội tụ và thuật toán chọn bậc phức tạp ($k > 1$).**

---

## 1. TIÊU ĐỀ & GIỚI THIỆU (ABSTRACT & INTRODUCTION — Section 1) — Động lực cốt lõi

| **English** | **Tiếng Việt** |
|-------------|----------------|
| **Central Question:** The Markov property simplifies time series inference in probabilistic ML by reducing a long chain to a product of short transition steps. However, on real high-dimensional data, how can we verify whether the order-1 Markov assumption actually holds? | **Câu hỏi trung tâm:** Tính chất Markov đơn giản hóa suy luận chuỗi thời gian trong Học máy xác suất bằng cách rút gọn chuỗi dài thành tích các bước chuyển tiếp ngắn. Tuy nhiên, trên dữ liệu thực tế nhiều chiều, làm sao kiểm chứng được giả thiết Markov bậc 1 có thực sự tồn tại hay không? |
| **Problem with Classical Methods (Curse of Dimensionality):** Traditional nonparametric tests (kernel smoothers, local polynomial regressions) suffer severely as dimension $d$ increases — data becomes sparse, neighborhood estimates unreliable, leading to **inflated Type I error** (falsely rejecting true Markov chains) or **low power** (missing non-Markov chains). | **Vấn đề của phương pháp cổ điển (Lời nguyền chiều):** Các phép kiểm định phi tham số truyền thống (làm mượt hạt nhân, hồi quy đa thức cục bộ) suy giảm nghiêm trọng khi chiều $d$ tăng — dữ liệu thưa thớt, ước lượng lân cận không tin cậy, dẫn đến **phóng đại sai lầm loại I** (bác bỏ nhầm chuỗi Markov đúng) hoặc **lực kiểm định thấp** (bỏ sót chuỗi không phải Markov). |
| **Proposed Solution:** Replace classical density estimation with **deep conditional generative models** — specifically **Mixture Density Networks (MDNs)** — to learn the transition distribution from current state $X_t$, generate synthetic data, and compare against reality. | **Giải pháp đề xuất:** Thay thế ước lượng mật độ cổ điển bằng **mô hình sinh có điều kiện sâu** — cụ thể là **Mạng mật độ hỗn hợp (MDN)** — để học phân phối chuyển tiếp từ trạng thái hiện tại $X_t$, sinh dữ liệu giả lập rồi đối chiếu với thực tế. |

---

## 2. PHÁT BIỂU BÀI TOÁN KIỂM ĐỊNH (HYPOTHESIS FORMULATION — Section 2.1)

| **English** | **Tiếng Việt** |
|-------------|----------------|
| **Intuitive Question:** *"Is the future $X_{t+1}$ truly independent of the past $X_{t-1}$ (history before $X_t$) given the present $X_t$?"* | **Câu hỏi trực quan:** *"Liệu tương lai $X_{t+1}$ có thực sự độc lập với quá khứ $X_{t-1}$ (lịch sử trước $X_t$) khi đã biết hiện tại $X_t$ hay không?"* |
| **$H_0$ (Null):** The time series satisfies the order-1 Markov property: $X_{t+1} \perp I_t \mid X_t$, where $I_t = \{X_t, X_{t-1}, \dots\}$ is the full history. | **$H_0$ (Giả thuyết không):** Chuỗi thời gian thỏa mãn tính chất Markov bậc 1: $X_{t+1} \perp I_t \mid X_t$, với $I_t = \{X_t, X_{t-1}, \dots\}$ là toàn bộ lịch sử. |
| **$H_A$ (Alternative):** The time series violates the order-1 Markov property. | **$H_A$ (Giả thuyết đối):** Chuỗi thời gian vi phạm tính chất Markov bậc 1. |
| **Key Transformation:** Conditional independence is re-expressed via **Conditional Characteristic Functions (CCF)**: $\phi(u \mid x) = \mathbb{E}[e^{i u^\top X_{t+1}} \mid X_t = x]$, $\psi(v \mid x) = \mathbb{E}[e^{i v^\top X_{t-1}} \mid X_t = x]$. | **Chuyển đổi then chốt:** Độc lập có điều kiện được viết lại qua **Hàm đặc trưng có điều kiện (CCF)**: $\phi(u \mid x) = \mathbb{E}[e^{i u^\top X_{t+1}} \mid X_t = x]$, $\psi(v \mid x) = \mathbb{E}[e^{i v^\top X_{t-1}} \mid X_t = x]$. |

---

## 3. THỐNG KÊ KIỂM ĐỊNH SONG TRÙNG BỀN VỮNG (DOUBLY ROBUST TEST STATISTIC — Section 2.2) — Ý tưởng cốt lõi

| **English** | **Tiếng Việt** |
|-------------|----------------|
| Instead of a single generative model, the authors combine **two** conditional generators: | Thay vì dùng 1 mô hình sinh đơn lẻ, tác giả kết hợp **hai** bộ sinh có điều kiện: |
| **Forward Generator:** Learns $f(X_{t+1} \mid X_t)$ — predicts future from present | **Bộ sinh tiến (Forward Generator):** Học $f(X_{t+1} \mid X_t)$ — dự đoán tương lai từ hiện tại |
| **Backward Generator:** Learns $f(X_{t-1} \mid X_t)$ — predicts past from present | **Bộ sinh lùi (Backward Generator):** Học $f(X_{t-1} \mid X_t)$ — dự đoán quá khứ từ hiện tại |
| **Why "Doubly Robust"?** The convolution of forward and backward residual products yields a bias that converges at a **parametric rate**, faster than either neural net alone. This is the key theoretical innovation. | **Tại sao "Song trùng bền vững"?** Tích chập của tích phần dư tiến-lùi cho sai số thiên vị hội tụ với **tốc độ tham số**, nhanh hơn mỗi mạng nơ-ron riêng lẻ. Đây là đổi mới lý thuyết then chốt. |

---

## 4. MẠNG MẬT ĐỘ HỖN HỢP — MDN (MIXTURE DENSITY NETWORKS — Section 3.1)

| **English** | **Tiếng Việt** |
|-------------|----------------|
| **Architecture:** Deep neural network (DNN) + Gaussian Mixture Model (GMM). Outputs mixture parameters: mixing weights $\alpha$, means $\mu$, standard deviations $\sigma$. | **Kiến trúc:** Mạng nơ-ron sâu (DNN) + Mô hình hỗn hợp Gaussian (GMM). Đầu ra: trọng số hỗn hợp $\alpha$, trung bình $\mu$, độ lệch chuẩn $\sigma$. |
| **Chain Rule Factorization** for multivariate $d$-dimensional output: $f(y \mid x) = f(y_1 \mid x) \prod_{j=2}^d f(y_j \mid x, y_1, \dots, y_{j-1})$. | **Phân rã theo quy tắc dây chuyền** cho đầu ra đa chiều $d$: $f(y \mid x) = f(y_1 \mid x) \prod_{j=2}^d f(y_j \mid x, y_1, \dots, y_{j-1})$. |
| **Training:** Adam optimizer, gradient clipping, negative log-likelihood loss. | **Huấn luyện:** Tối ưu Adam, cắt gradient, hàm mất mát log-likelihood âm. |

---

## 5. THUẬT TOÁN KIỂM ĐỊNH — ALGORITHM 1 (Section 3.2) — 5 BƯỚC

| **English** | **Tiếng Việt** |
|-------------|----------------|
| **Input:** Time series $\{X_t\}_{t=1}^T \in \mathbb{R}^d$. Hyperparameters: $L$ (chunks), $B$ (projection vectors), $Q$ (max lag), $M$ (samples per generator), $G$ (mixture components via CV), $\alpha$ (significance level). | **Đầu vào:** Chuỗi thời gian $\{X_t\}_{t=1}^T \in \mathbb{R}^d$. Siêu tham số: $L$ (số đoạn), $B$ (vector chiếu), $Q$ (trễ tối đa), $M$ (mẫu/ bộ sinh), $G$ (thành phần hỗn hợp qua CV), $\alpha$ (mức ý nghĩa). |
| **Step 1: Sample Splitting / Cross-Fitting** — Split into $L$ non-overlapping chunks $I(\ell)$. Build cumulative training sets $\bar{I}(\ell) = \bigcup_{j=1}^\ell I(j)$. Train on $\bar{I}(\ell)$, evaluate on $I(\ell+1)$ (avoids overfitting). | **Bước 1: Chia mẫu / Cross-Fitting** — Chia thành $L$ đoạn không giao nhau $I(\ell)$. Xây tập huấn luyện tích lũy $\bar{I}(\ell) = \bigcup_{j=1}^\ell I(j)$. Huấn luyện trên $\bar{I}(\ell)$, đánh giá trên $I(\ell+1)$ (tránh overfitting). |
| **Step 2: Conditional Generators & Sampling** — Train Forward & Backward MDNs on $\bar{I}(\ell)$. At each conditioning point in test chunk, draw $M$ synthetic $d$-dim observations. Estimate CCFs $\hat{\phi}$ and $\hat{\psi}$ from these $M$ samples. | **Bước 2: Bộ sinh có điều kiện & Sinh mẫu** — Huấn luyện MDN tiến & lùi trên $\bar{I}(\ell)$. Tại mỗi điểm điều kiện trong chunk test, vẽ $M$ quan sát giả lập $d$ chiều. Ước lượng CCF $\hat{\phi}$ và $\hat{\psi}$ từ $M$ mẫu này. |
| **Step 3: Test Statistic $\hat{S}$** — Compute doubly robust residual products across $B$ random projections and lags $q = 2, \dots, Q$. $\hat{S}$ = maximum (scaled) deviation across all projections and lags. | **Bước 3: Thống kê kiểm định $\hat{S}$** — Tính tích phần dư song trùng bền vững trên $B$ vector chiếu ngẫu nhiên và trễ $q = 2, \dots, Q$. $\hat{S}$ = độ lệch tối đa (đã chuẩn hóa) trên tất cả chiếu và trễ. |
| **Step 4: Critical Value via High-Dimensional Multiplier Bootstrap** — Generate bootstrap replicates under $H_0$. Obtain $\hat{c}_\alpha$ (or $p$-value). | **Bước 4: Ngưỡng tới hạn qua Bootstrap nhân tử đa chiều** — Sinh các bản sao bootstrap dưới $H_0$. Thu được $\hat{c}_\alpha$ (hoặc $p$-value). |
| **Step 5: Decision** — Reject $H_0$ if $\hat{S} > \hat{c}_\alpha$ (equiv. $p\text{-value} \le \alpha$). For order determination (Sec 3.3): sequentially test $k = 1, 2, \dots$; estimated order = first $k$ where $H_0$ not rejected. | **Bước 5: Quyết định** — Bác bỏ $H_0$ nếu $\hat{S} > \hat{c}_\alpha$ (tương đương $p\text{-value} \le \alpha$). Để chọn bậc (Mục 3.3): test lần lượt $k = 1, 2, \dots$; bậc ước lượng = $k$ đầu tiên không bác bỏ $H_0$. |

---

## 6. CÁC SIÊU THAM SỐ CHÍNH (KEY HYPERPARAMETERS — Section 5)

| Tham số | Ký hiệu | Giá trị bài báo | Mô tả / Description |
|---------|---------|----------------|---------------------|
| Số chunks | $L$ | 3 | Số đoạn chia cross-fitting / Cross-fitting splits |
| Vector chiếu | $B$ | 1000 | Tần số ngẫu nhiên cho CCF / Random frequencies for CCF |
| Trễ tối đa | $Q$ | 10 | Trễ thời gian lớn nhất trong thống kê / Max temporal lag in statistic |
| Mẫu Monte Carlo | $M$ | 100 | Số bản sao sinh tại mỗi điểm điều kiện / Synthetic draws per conditioning point |
| Thành phần hỗn hợp | $G$ | CV từ {1,3,5,7} | Số thành phần GMM trong MDN / GMM components in MDN |
| Mức ý nghĩa | $\alpha$ | 0.05 | Mức kiểm định / Test level |
| Nút ẩn | $U$ | 20 hoặc 40 | Chiều tầng ẩn MDN / MDN hidden layer width |
| Số vòng Adam | — | 6000 | Số bước huấn luyện / Training steps |
| Tốc độ học | — | 0.005 | Learning rate của Adam / Adam learning rate |

---

## 7. KỊCH BẢN TEST ĐƯỢC CHỌN CỦA THÀNH VIÊN 2 — TEST BẬC 1 NHẸ NHẨT

| **English** | **Tiếng Việt** |
|-------------|----------------|
| **Chosen Configuration (Matches Paper's Table 2, Temperature):** | **Cấu hình được chọn (Khớp Bảng 2 bài báo, Temperature):** |
| **Data:** `data/7cityMonth.dat` — 7 cities in East China, monthly temperature, 45 years (540 months), deseasonalized (12-month seasonal component removed) | **Dữ liệu:** `data/7cityMonth.dat` — 7 thành phố Đông Trung Quốc, nhiệt độ hàng tháng, 45 năm (540 tháng), đã khử mùa vụ (bỏ thành phần mùa vụ 12 tháng) |
| **Shape:** $(T=540, d=7)$ | **Kích thước:** $(T=540, d=7)$ |
| **Test:** Order-1 only (`test_lag = 1`) | **Test:** Chỉ bậc 1 (`test_lag = 1`) |
| **Pipeline:** `real_cv(config, series)` → `real(config, series)` from `markov_test/REAL.py` | **Pipeline:** `real_cv(config, series)` → `real(config, series)` từ `markov_test/REAL.py` |
| **CV:** Automatically selects $k_{\text{forward}}, k_{\text{backward}} \in \{1,3,5,7\}$ | **CV:** Tự động chọn $k_{\text{forward}}, k_{\text{backward}} \in \{1,3,5,7\}$ |
| **Paper's Reported Result:** $p = 0.110$ → **Accept $H_0$** (consistent with order-1 Markov) | **Kết quả bài báo:** $p = 0.110$ → **Chấp nhận $H_0$** (phù hợp Markov bậc 1) |

| **English** | **Tiếng Việt** |
|-------------|----------------|
| **Why This Scenario?** | **Tại sao chọn kịch bản này?** |
| Single run for `test_lag = 1` (no loop over $k=1..12$, no 500 simulation reps) | Chạy 1 lần cho `test_lag = 1` (không lặp $k=1..12$, không lặp mô phỏng 500 lần) |
| Data already available in repo | Dữ liệu đã có sẵn trong repo |
| Direct $(T, d)$ array interface → Member 3 can reuse pipeline unchanged for new domain | Giao diện mảng $(T, d)$ trực tiếp → Thành viên 3 tái dùng pipeline nguyên vẹn cho domain mới |

---

## 8. ỨNG DỤNG DỮ LIỆU THỰC TẾ — BẢNG 2 THAM CHIẾU (REAL DATA — TABLE 2, Section 6)

| Dataset / Bộ dữ liệu | $d$ | $T$ | $p$-value ($k=1$) | Conclusion / Kết luận ($\alpha=0.05$) |
|----------------------|-----|-----|-------------------|--------------------------------------|
| **Temperature** (7cityMonth.dat) | 7 | 528 | **0.110** | Accept $H_0$ ✓ / Chấp nhận $H_0$ ✓ |
| PM2.5 (Beijing, 74 stations) | 74 | 731 | 0.394 | Accept $H_0$ ✓ / Chấp nhận $H_0$ ✓ |
| OhioT1DM (Diabetes, $N=6$ patients) | 6+ | 1100 | — | Multi-trajectory extension / Mở rộng đa quỹ đạo |

**Mục tiêu tái lập của Thành viên 2:** Temperature $p \approx 0.11$ (cho phép chênh lệch nhỏ do phiên bản TF, random seed, nhiễu Monte Carlo).

---

## 9. GIAO DIỆN INPUT / OUTPUT — BÀI BÁO vs. REPO CODE GỐC

### Bài báo (Algorithm 1)

| Thành phần / Component | Quy cách / Specification |
|------------------------|--------------------------|
| **Input Data** | $\{X_t\}_{t=1}^T$, $X_t \in \mathbb{R}^d$ |
| **Input Params** | $L, B, Q, M, G, \alpha$ |
| **Processing** | $L$ chunks, cross-fitting, MDN forward/backward, $M$ samples, $\hat{S}$, Bootstrap |
| **Output** | $\hat{S}, \hat{c}_\alpha$, decision; order $k$ if sequential |

### Repo Code Gốc (`markov_test/`)

| Thành phần / Component | Quy cách / Specification |
|------------------------|--------------------------|
| **Input Data** | `series` (2D numpy $(T, d)$) cho `REAL.py`; mô phỏng nội bộ cho `MDN_*_CV.py`; Python `list` cặp `[X, A]` cho `_core_test_fun.py` / OhioT1DM |
| **Input Params** | `config` (`Setting`): `test_lag`, `L`, `B`, `M`, `Q`, `lr`, `num_h`, `n_iter`, `cv_numk=[1,3,5,7]` |
| **Processing** | `real_cv()`/`simulate_cv()` cho CV → `real()`/`simulate()` cho test; `tf.GradientTape` thủ công + `tfp.distributions.MixtureSameFamily` + Adam |
| **Output** | Chỉ `pValues` (không có $\hat{S}$, $\hat{c}_\alpha$); $\alpha$ áp dụng bên ngoài |

---

## 10. MÔI TRƯỜNG TÁI LẬP & MODULE KAGGLE CỦA THÀNH VIÊN 2

### Yêu cầu gốc (Repo README)
- Python 3.6, NumPy 1.18.5, SciPy 1.5.4, Torch 1.0.0, TensorFlow 2.1.3, scikit-learn 0.23.2, `tensorflow_probability`

### Giải pháp của Thành viên 2 (Tương thích Kaggle)

| **English** | **Tiếng Việt** |
|-------------|----------------|
| **File:** `Thanh_vien_2_Thuc_nghiem/kaggle/markov_test_kaggle.py` | **File:** `Thanh_vien_2_Thuc_nghiem/kaggle/markov_test_kaggle.py` |
| **Pure TensorFlow 2.x** (`@tf.function`, `float64`, TF variables) | **TensorFlow 2.x thuần túy** (`@tf.function`, `float64`, biến TF) |
| **No `tensorflow_probability` or Keras version dependencies** | **Không phụ thuộc `tensorflow_probability` hay phiên bản Keras** |
| **Mathematically verified:** `|S_hat_diff| < 1e-10`, `|Sigma_q_diff| < 1e-10` vs. original `_core_test_fun.py` | **Đã verify toán học:** `|S_hat_diff| < 1e-10`, `|Sigma_q_diff| < 1e-10` so với `_core_test_fun.py` gốc |
| **Bug fixes:** Handles $d=1$ edge case, uses `scipy.linalg.eigh` for PSD sqrt (no complex errors) | **Sửa lỗi:** Xử lý trường hợp $d=1$, dùng `scipy.linalg.eigh` cho căn bậc 2 PSD (không lỗi số phức) |

### Cấu hình chuẩn bàn giao cho Thành viên 3

```python
MarkovTestConfig(
    test_lag=1, chunks=3, n_proj=1000, n_gen=100, max_lag_q=10,
    lr=0.005, num_h=40, n_iter=6000, cv_numk=[1,3,5,7],
    bootstrap_reps=1000, alpha=0.05
)
```

---

## 11. KẾT QUẢ MÔ PHỎNG — TRỰC GIÁC TRỰC QUAN CỦA THÀNH VIÊN 2 (Giai đoạn 2 / Stage 2)

### Thiết kế
Hai quá trình VAR, $d=2, T=600$, burn-in 1000, nhiễu $\mathcal{N}(0, 0.5 I_2)$

| Series / Chuỗi | Model / Mô hình | Bán kính phổ / Spectral Radius | Tương quan phần dư vs $X_{t-2}$ / Residual vs $X_{t-2}$ Correlation | Tỷ lệ bác bỏ 200 seeds / 200-Seed Rejection Rate | Conclusion / Kết luận |
|----------------|-----------------|-------------------------------|------------------------------------------------------------|-----------------------------------------------|----------------------|
| **1 (Markov)** | $X_t = A_1 X_{t-1} + \varepsilon_t$ | 0.6782 | $r \approx 0.007, p=0.86$ | **4.5%** (9/200) | Sai lầm loại I được kiểm soát / Type I error controlled |
| **2 (Non-Markov)** | $X_t = B_1 X_{t-1} + B_2 X_{t-2} + \varepsilon_t$ | 0.7935 | $r \approx -0.55, p<10^{-48}$ | **100%** (200/200) | Lực kiểm định = 1 / Power = 1 |

### Trực giác hình ảnh (Hình 2 / Figure 2)

| **English** | **Tiếng Việt** |
|-------------|----------------|
| Top row: Conditional density $X_t \mid X_{t-1}$ — looks similar for both | Hàng trên: Mật độ có điều kiện $X_t \mid X_{t-1}$ — trông giống nhau cho cả hai |
| Bottom row: Residual $e_t = X_t - \hat{X}_t(X_{t-1})$ vs $X_{t-2}$ — **Series 1: random scatter; Series 2: strong negative trend** | Hàng dưới: Phần dư $e_t = X_t - \hat{X}_t(X_{t-1})$ vs $X_{t-2}$ — **Chuỗi 1: tán xạ ngẫu nhiên; Chuỗi 2: xu hướng âm mạnh** |

---

## 12. KẾT QUẢ TÁI LẬP GIAI ĐOẠN 3 (Stage 3 Reproduction — Member 2's Kaggle Runs)

| Scenario / Kịch bản | Data / Dữ liệu | $T, d$ | $k_{\text{fwd}}/k_{\text{bwd}}$ | $\hat{S} / \hat{c}_{0.05}$ | $p$-value | Decision / Quyết định | Matches Paper? / Khớp bài báo? |
|---------------------|----------------|--------|--------------------------------|---------------------------|-----------|----------------------|-------------------------------|
| **3A: Temperature** | `7cityMonth.dat` (deseasonalized) | 540, 7 | 7 / 7 | 3.4051 / 3.6793 | **0.203** | Accept $H_0$ / Chấp nhận $H_0$ | ✓ (Paper: 0.110) |
| **3B: VAR(3) Model 1** | Simulated, seed=0 | 500, 3 | 3 / 3 | 3.3048 / 3.1613 | **0.024** | Reject $H_0$ / Bác bỏ $H_0$ | ✓ (True order=3 / Bậc thực=3) |

**Lưu ý:** Chênh lệch $p$-value nhỏ trên Temperature (0.203 vs 0.110) do TF 2.21 vs 2.1.3, random seed, và nhiễu Monte Carlo — **quyết định thống kê giống hệt nhau**.

---

## 13. GIẢI THÍCH Ý NGHĨA THỐNG KÊ CỦA ĐẦU RA

| **English** | **Tiếng Việt** |
|-------------|----------------|
| **$\hat{S}$ (Test Statistic):** Maximum standardized deviation between empirical and synthetic CCFs across all $B=1000$ projections and lags $q=2..10$. Under $H_0$, only finite-sample noise; under $H_A$, systematic bias from omitted lags. | **$\hat{S}$ (Thống kê kiểm định):** Độ lệch chuẩn hóa tối đa giữa CCF thực nghiệm và giả lập trên tất cả $B=1000$ chiếu và trễ $q=2..10$. Dưới $H_0$: chỉ nhiễu mẫu hữu hạn; dưới $H_A$: sai lệch hệ thống do bỏ sót trễ. |
| **$\hat{c}_\alpha$ (Critical Value):** $(1-\alpha)$-quantile of bootstrap distribution. `VAR(1)`: $\hat{S} \approx 2.25 < 2.70$; `Temperature`: $3.41 < 3.68$; `VAR(2)`: $6.41 > 2.90$; `VAR(3)`: $3.30 > 3.16$. | **$\hat{c}_\alpha$ (Ngưỡng tới hạn):** Phân vị $(1-\alpha)$ của phân phối bootstrap. `VAR(1)`: $\hat{S} \approx 2.25 < 2.70$; `Temperature`: $3.41 < 3.68$; `VAR(2)`: $6.41 > 2.90$; `VAR(3)`: $3.30 > 3.16$. |
| **$p$-value:** Proportion of bootstrap stats $\ge |\hat{S}|$. Uniform on $U(0,1)$ under $H_0$ (empirical: mean 0.498, median 0.500). | **$p$-value:** Tỷ lệ bootstrap stat $\ge |\hat{S}|$. Phân bố đều $U(0,1)$ dưới $H_0$ (thực nghiệm: TB 0.498, trung vị 0.500). |
| **Type I Error:** 4.5% at $\alpha=5\%$ — well controlled. | **Sai lầm loại I:** 4.5% tại $\alpha=5\%$ — kiểm soát tốt. |
| **Power:** 100% for clear violations (VAR(2), VAR(3)). | **Lực kiểm định:** 100% cho vi phạm rõ rệt (VAR(2), VAR(3)). |

---

## 14. BÀN GIAO CHO THÀNH VIÊN 1 (LÝ THUYẾT & VÍ DỤ TRỰC QUAN)

### Cung cấp / Provide

| **English** | **Tiếng Việt** |
|-------------|----------------|
| 200-seed summary table (VAR(1) vs VAR(2)) | Bảng tóm tắt 200 seeds (VAR(1) vs VAR(2)) |
| Stage 3 reproduction results (Temperature, VAR(3)) | Kết quả tái lập Giai đoạn 3 (Temperature, VAR(3)) |
| Visual intuition: Figure 2 (conditional density match vs residual trend) | Trực giác hình ảnh: Hình 2 (mật độ điều kiện khớp vs xu hướng phần dư) |
| Bilingual reference: `Noi_dung_trong_tam_Zhou_2023_Song_Ngu.md` for theory explanation | Tài liệu song ngữ: `Noi_dung_trong_tam_Zhou_2023_Song_Ngu.md` để giải thích lý thuyết |

### Thành viên 1 sử dụng cho / Member 1 Uses For

| **English** | **Tiếng Việt** |
|-------------|----------------|
| Phase 2: Visual example of Markov vs non-Markov | Giai đoạn 2: Ví dụ trực quan Markov vs không Markov |
| Phase 3: Plain-language explanation of forward-backward generative testing | Giai đoạn 3: Giải giải thích ngôn ngữ tự nhiên cơ chế test sinh tiến-lùi |
| Phase 4: Final thesis editing & coherence | Giai đoạn 4: Biên tập và rà soát tính mạch lạc tiểu luận |

---

## 15. BÀN GIAO CHO THÀNH VIÊN 3 (DOMAIN MỚI & SO SÁNH)

### Cung cấp / Provide

| **English** | **Tiếng Việt** |
|-------------|----------------|
| **Pipeline:** `markov_test_kaggle.py` with `MarkovTestConfig` class | **Pipeline:** `markov_test_kaggle.py` với class `MarkovTestConfig` |
| **Input Format:** `series` = numpy 2D array `(T, d)`, `float64`, no NaN/Inf, deseasonalized if needed | **Định dạng đầu vào:** `series` = mảng numpy 2D `(T, d)`, `float64`, không NaN/Inf, đã khử mùa vụ nếu cần |
| **Standard Config:** (see Section 10) | **Cấu hình chuẩn:** (xem Mục 10) |

### Cách sử dụng / Usage

```python
from markov_test_kaggle import MarkovTestConfig, run_real_cv, run_real_test
import numpy as np

series = np.load("domain_new_data.npy")  # (T, d)
config = MarkovTestConfig(n_obs=series.shape[0], x_dims=series.shape[1])
k_fwd, k_bwd = run_real_cv(config, series)
config.k_forward, config.k_backward = k_fwd, k_bwd
result = run_real_test(config, series)
# result: p_value, s_hat, c_alpha, k_forward, k_backward, reject_h0
```

### Kết quả tham chiếu để so sánh / Reference Results for Comparison

| Dataset / Bộ dữ liệu | $p$-value | Decision / Quyết định |
|----------------------|-----------|----------------------|
| Temperature (Paper) | 0.110 | Accept $H_0$ / Chấp nhận $H_0$ |
| Temperature (Repro) | 0.203 | Accept $H_0$ / Chấp nhận $H_0$ |
| VAR(3) seed=0 | 0.024 | Reject $H_0$ / Bác bỏ $H_0$ |

### Thành viên 3 giao / Member 3 Delivers

| **English** | **Tiếng Việt** |
|-------------|----------------|
| New domain $p$-value, decision, comparison table, interpretation | $p$-value domain mới, quyết định, bảng so sánh, diễn giải |

---

## 16. TRA CỨU NHANH — VỊ TRÍ FILE TRONG REPO

```
DS101_Thesis_GitHub/
├── Thanh_vien_2_Phan_cong/
│   ├── markov_test/                           # Repo gốc tác giả
│   │   ├── markov_test/REAL.py                # Hàm cốt lõi: real_cv, real
│   │   ├── data/7cityMonth.dat                # Dữ liệu Temperature (540×7)
│   │   └── command.ls                         # Lệnh chạy gốc
│   ├── Thanh_vien_2_Thuc_nghiem/
│   │   ├── Bao_cao_Tong_hop_Thanh_vien_2.md   # Báo cáo đầy đủ 4 giai đoạn
│   │   ├── data/
│   │   │   ├── stage2_var1_markov.npy         # Chuỗi VAR(1) (600×2)
│   │   │   ├── stage2_var2_nonmarkov.npy      # Chuỗi VAR(2) (600×2)
│   │   │   ├── stage3_temp_7city_deseasonalized.npy  # Temp (540×7)
│   │   │   └── stage3_var3_paper_seed0.npy    # VAR(3) (500×3)
│   │   ├── figures/                           # 4 PNG: quỹ đạo, trực giác, temp, 200-seeds
│   │   ├── kaggle/
│   │   │   ├── markov_test_kaggle.py          # MODULE TF 2.x TUÂN HOÀN
│   │   │   ├── run_all_stages_kaggle.py       # Script pipeline đầy đủ
│   │   │   └── kaggle_markov_test_tv2.ipynb   # Notebook Kaggle
│   │   └── scripts/test_local_pipeline.py     # Verify: tương đương toán học < 1e-10
│   ├── Huong_dan_Zhou_2023_va_Scope_Thanh_vien_2.md  # Hướng dẫn scope này
│   ├── Noi_dung_trong_tam_Zhou_2023_Song_Ngu.md      # Tài liệu tham chiếu song ngữ
│   └── Zhou_2023_Paper_English_Consolidated_Member2_Scope.md  # Bản tiếng Anh
```

---

## 17. TÓM TẮT PHẠM VI THÀNH VIÊN 2 — TL;DR

| **English** | **Tiếng Việt** |
|-------------|----------------|
| **Member 2 delivers:** A verified, self-contained TensorFlow 2.x implementation of the Zhou et al. (2023) order-1 Markov test using doubly-robust MDN forward/backward generators. The lightweight scenario runs `real_cv → real` on the Temperature dataset (`7cityMonth.dat`, 540×7) reproducing the paper's "accept $H_0$" conclusion ($p \approx 0.2$ vs paper's 0.11). The module `markov_test_kaggle.py` exposes a clean `MarkovTestConfig` + `run_real_cv` + `run_real_test` API accepting a `(T, d)` numpy array, with all paper hyperparameters ($L=3, B=1000, M=100, Q=10, \text{CV } G \in \{1,3,5,7\}$) as defaults. Member 3 only needs to preprocess their domain data to a clean `(T, d)` float64 array and call the three functions. Member 1 receives the simulation evidence (VAR(1) Type I = 4.5%, VAR(2) Power = 100%) and visual intuition (residuals vs $X_{t-2}$) for thesis exposition. | **Thành viên 2 giao:** Một triển khai TensorFlow 2.x tự chứa, đã verify, của bài kiểm định Markov bậc 1 Zhou et al. (2023) dùng bộ sinh MDN tiến-lùi song trùng bền vững. Kịch bản nhẹ chạy `real_cv → real` trên Temperature (`7cityMonth.dat`, 540×7) tái lập kết luận "chấp nhận $H_0$" của bài báo ($p \approx 0.2$ vs 0.11 của paper). Module `markov_test_kaggle.py` cung cấp API sạch `MarkovTestConfig` + `run_real_cv` + `run_real_test` nhận mảng numpy `(T, d)`, với toàn bộ siêu tham số bài báo ($L=3, B=1000, M=100, Q=10, \text{CV } G \in \{1,3,5,7\}$) làm mặc định. Thành viên 3 chỉ cần tiền xử lý dữ liệu domain mới thành mảng `(T, d)` float64 sạch và gọi 3 hàm. Thành viên 1 nhận bằng chứng mô phỏng (VAR(1) loại I = 4.5%, VAR(2) lực = 100%) và trực giác hình ảnh (phần dư vs $X_{t-2}$) cho phần trình bày tiểu luận. |

---

*File này hợp nhất: **Paper PDF (tiếng Anh)** + **Tài liệu song ngữ** + **Hướng dẫn Scope** → thành **một tài liệu song ngữ Việt-Anh duy nhất** tập trung chính xác vào phạm vi Thành viên 2.*