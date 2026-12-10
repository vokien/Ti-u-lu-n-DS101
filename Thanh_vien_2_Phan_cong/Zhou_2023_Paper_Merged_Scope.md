# Zhou et al. (2023) — Paper Content for Member 2's Scope
## "Testing for the Markov Property in Time Series via Deep Conditional Generative Learning"
### JRSSB, Vol. 85, No. 4, pp. 1204-1222

> **Member 2's Scope / Phạm vi Thành viên 2:** Focus on **Markov order-1 testing via deep conditional generative models (MDN)**, select **one lightweight test scenario** (`REAL.py` on `data/7cityMonth.dat`), standardize the `(T, d)` input pipeline for Member 3's reuse on a new domain. **Exclude all theorems, convergence proofs, and complex order-selection algorithms (k > 1).** / Tập trung vào **kiểm định Markov bậc 1 bằng mô hình sinh sâu (MDN)**, chọn **1 kịch bản test nhẹ nhất** (`REAL.py` trên `data/7cityMonth.dat`), chuẩn hóa pipeline đầu vào `(T, d)` để **Thành viên 3** tái sử dụng cho domain mới. **Loại bỏ hoàn toàn các định lý, chứng minh hội tụ và thuật toán chọn bậc phức tạp ($k > 1$).**

---

## 1. ABSTRACT & INTRODUCTION — TIÊU ĐỀ & GIỚI THIỆU (Section 1) — Core Motivation / Động lực cốt lõi

### English

**Central Question:** The Markov property simplifies time series inference in probabilistic ML by reducing a long chain to a product of short transition steps. However, on real high-dimensional data, how can we verify whether the order-1 Markov assumption actually holds?

**Problem with Classical Methods (Curse of Dimensionality):** Traditional nonparametric tests (kernel smoothers, local polynomial regressions) suffer severely as dimension $d$ increases — data becomes sparse, neighborhood estimates unreliable, leading to **inflated Type I error** (falsely rejecting true Markov chains) or **low power** (missing non-Markov chains).

**Proposed Solution:** Replace classical density estimation with **deep conditional generative models** — specifically **Mixture Density Networks (MDNs)** — to learn the transition distribution from current state $X_t$, generate synthetic data, and compare against reality.

### Tiếng Việt

**Câu hỏi trung tâm:** Tính chất Markov đơn giản hóa suy luận chuỗi thời gian trong Học máy xác suất bằng cách rút gọn chuỗi dài thành tích các bước chuyển tiếp ngắn. Tuy nhiên, trên dữ liệu thực tế nhiều chiều, làm sao kiểm chứng được giả thiết Markov bậc 1 có thực sự tồn tại hay không?

**Vấn đề của phương pháp cổ điển (Lời nguyền chiều):** Các phép kiểm định phi tham số truyền thống (làm mượt hạt nhân, hồi quy đa thức cục bộ) suy giảm nghiêm trọng khi chiều $d$ tăng — dữ liệu thưa thớt, ước lượng lân cận không tin cậy, dẫn đến **phóng đại sai lầm loại I** (bác bỏ nhầm chuỗi Markov đúng) hoặc **lực kiểm định thấp** (bỏ sót chuỗi không phải Markov).

**Giải pháp đề xuất:** Thay thế ước lượng mật độ cổ điển bằng **mô hình sinh có điều kiện sâu** — cụ thể là **Mạng mật độ hỗn hợp (MDN)** — để học phân phối chuyển tiếp từ trạng thái hiện tại $X_t$, sinh dữ liệu giả lập rồi đối chiếu với thực tế.

---

## 2. HYPOTHESIS FORMULATION — PHÁT BIỂU BÀI TOÁN KIỂM ĐỊNH (Section 2.1)

### English

**Intuitive Question:** *"Is the future $X_{t+1}$ truly independent of the past $X_{t-1}$ (history before $X_t$) given the present $X_t$?"*

- **$H_0$ (Null):** The time series satisfies the order-1 Markov property:  
  $X_{t+1} \perp I_t \mid X_t$, where $I_t = \{X_t, X_{t-1}, \dots\}$ is the full history.
  
- **$H_A$ (Alternative):** The time series violates the order-1 Markov property.

**Key Transformation:** Conditional independence is re-expressed via **Conditional Characteristic Functions (CCF)**:
$$\phi(u \mid x) = \mathbb{E}[e^{i u^\top X_{t+1}} \mid X_t = x]$$
$$\psi(v \mid x) = \mathbb{E}[e^{i v^\top X_{t-1}} \mid X_t = x]$$

### Tiếng Việt

**Câu hỏi trực quan:** *"Liệu tương lai $X_{t+1}$ có thực sự độc lập với quá khứ $X_{t-1}$ (lịch sử trước $X_t$) khi đã biết hiện tại $X_t$ hay không?"*

- **$H_0$ (Giả thuyết không):** Chuỗi thời gian thỏa mãn tính chất Markov bậc 1:  
  $X_{t+1} \perp I_t \mid X_t$, với $I_t = \{X_t, X_{t-1}, \dots\}$ là toàn bộ lịch sử.
  
- **$H_A$ (Giả thuyết đối):** Chuỗi thời gian vi phạm tính chất Markov bậc 1.

**Chuyển đổi then chốt:** Độc lập có điều kiện được viết lại qua **Hàm đặc trưng có điều kiện (CCF)**:
$$\phi(u \mid x) = \mathbb{E}[e^{i u^\top X_{t+1}} \mid X_t = x]$$
$$\psi(v \mid x) = \mathbb{E}[e^{i v^\top X_{t-1}} \mid X_t = x]$$

---

## 3. DOUBLY ROBUST TEST STATISTIC — THỐNG KÊ KIỂM ĐỊNH SONG TRÙNG BỀN VỮNG (Section 2.2) — Core Idea / Ý tưởng cốt lõi

### English

Instead of a single generative model, the authors combine **two** conditional generators:

- **Forward Generator:** Learns $f(X_{t+1} \mid X_t)$ — predicts future from present
- **Backward Generator:** Learns $f(X_{t-1} \mid X_t)$ — predicts past from present

**Why "Doubly Robust"?** The convolution of forward and backward residual products yields a bias that converges at a **parametric rate**, faster than either neural net alone. This is the key theoretical innovation.

### Tiếng Việt

Thay vì dùng 1 mô hình sinh đơn lẻ, tác giả kết hợp **hai** bộ sinh có điều kiện:

- **Bộ sinh tiến (Forward Generator):** Học $f(X_{t+1} \mid X_t)$ — dự đoán tương lai từ hiện tại
- **Bộ sinh lùi (Backward Generator):** Học $f(X_{t-1} \mid X_t)$ — dự đoán quá khứ từ hiện tại

**Tại sao "Song trùng bền vững"?** Tích chập của tích phần dư tiến-lùi cho sai số thiên vị hội tụ với **tốc độ tham số**, nhanh hơn mỗi mạng nơ-ron riêng lẻ. Đây là đổi mới lý thuyết then chốt.

---

## 4. MIXTURE DENSITY NETWORKS — MDN (Section 3.1)

### English

**Architecture:** 
- Deep neural network (DNN) + Gaussian Mixture Model (GMM)
- Outputs parameters of a mixture: mixing weights $\alpha$, means $\mu$, standard deviations $\sigma$
- **Chain Rule Factorization** for multivariate $d$-dimensional output:  
  $f(y \mid x) = f(y_1 \mid x) \prod_{j=2}^d f(y_j \mid x, y_1, \dots, y_{j-1})$

**Training:** Adam optimizer, gradient clipping, negative log-likelihood loss.

### Tiếng Việt

**Kiến trúc:** 
- Mạng nơ-ron sâu (DNN) + Mô hình hỗn hợp Gaussian (GMM)
- Đầu ra: trọng số hỗn hợp $\alpha$, trung bình $\mu$, độ lệch chuẩn $\sigma$
- **Phân rã theo quy tắc dây chuyền** cho đầu ra đa chiều $d$:  
  $f(y \mid x) = f(y_1 \mid x) \prod_{j=2}^d f(y_j \mid x, y_1, \dots, y_{j-1})$

**Huấn luyện:** Tối ưu Adam, cắt gradient, hàm mất mát log-likelihood âm.

---

## 5. TESTING PROCEDURE — ALGORITHM 1 (Section 3.2) — 5 Steps / 5 BƯỚC

### English

**Input:** 
- Time series $\{X_t\}_{t=1}^T \in \mathbb{R}^d$
- Hyperparameters: $L$ (chunks), $B$ (projection vectors), $Q$ (max lag), $M$ (samples per generator), $G$ (mixture components via CV), $\alpha$ (significance level)

**Step 1: Sample Splitting / Cross-Fitting**
- Split series into $L$ non-overlapping chunks $I(\ell)$
- Build cumulative training sets $\bar{I}(\ell) = \bigcup_{j=1}^\ell I(j)$
- Use $\bar{I}(\ell)$ to train, $I(\ell+1)$ to evaluate (avoids overfitting)

**Step 2: Conditional Generators & Sampling**
- Train Forward & Backward MDNs on $\bar{I}(\ell)$
- At each conditioning point in test chunk $I(\ell+1)$, draw $M$ synthetic $d$-dimensional observations
- Estimate CCFs $\hat{\phi}$ and $\hat{\psi}$ from these $M$ samples

**Step 3: Test Statistic $\hat{S}$**
- Compute doubly robust residual products across $B$ random projection vectors and lags $q = 2, \dots, Q$
- $\hat{S}$ = maximum (scaled) deviation across all projections and lags

**Step 4: Critical Value via High-Dimensional Multiplier Bootstrap**
- Generate bootstrap replicates of the test statistic under $H_0$
- Obtain $\hat{c}_\alpha$ (or $p$-value)

**Step 5: Decision**
- Reject $H_0$ if $\hat{S} > \hat{c}_\alpha$ (equivalently $p\text{-value} \le \alpha$)
- For order determination (Section 3.3): sequentially test $k = 1, 2, \dots$; estimated order = first $k$ where $H_0$ is not rejected

### Tiếng Việt

**Đầu vào:** 
- Chuỗi thời gian $\{X_t\}_{t=1}^T \in \mathbb{R}^d$
- Siêu tham số: $L$ (số đoạn), $B$ (vector chiếu), $Q$ (trễ tối đa), $M$ (mẫu/ bộ sinh), $G$ (thành phần hỗn hợp qua CV), $\alpha$ (mức ý nghĩa)

**Bước 1: Chia mẫu / Cross-Fitting**
- Chia thành $L$ đoạn không giao nhau $I(\ell)$
- Xây tập huấn luyện tích lũy $\bar{I}(\ell) = \bigcup_{j=1}^\ell I(j)$
- Huấn luyện trên $\bar{I}(\ell)$, đánh giá trên $I(\ell+1)$ (tránh overfitting)

**Bước 2: Bộ sinh có điều kiện & Sinh mẫu**
- Huấn luyện MDN tiến & lùi trên $\bar{I}(\ell)$
- Tại mỗi điểm điều kiện trong chunk test $I(\ell+1)$, vẽ $M$ quan sát giả lập $d$ chiều
- Ước lượng CCF $\hat{\phi}$ và $\hat{\psi}$ từ $M$ mẫu này

**Bước 3: Thống kê kiểm định $\hat{S}$**
- Tính tích phần dư song trùng bền vững trên $B$ vector chiếu ngẫu nhiên và trễ $q = 2, \dots, Q$
- $\hat{S}$ = độ lệch tối đa (đã chuẩn hóa) trên tất cả chiếu và trễ

**Bước 4: Ngưỡng tới hạn qua Bootstrap nhân tử đa chiều**
- Sinh các bản sao bootstrap của thống kê kiểm định dưới $H_0$
- Thu được $\hat{c}_\alpha$ (hoặc $p$-value)

**Bước 5: Quyết định**
- Bác bỏ $H_0$ nếu $\hat{S} > \hat{c}_\alpha$ (tương đương $p\text{-value} \le \alpha$)
- Để chọn bậc (Mục 3.3): test lần lượt $k = 1, 2, \dots$; bậc ước lượng = $k$ đầu tiên không bác bỏ $H_0$

---

## 6. KEY HYPERPARAMETERS — CÁC SIÊU THAM SỐ CHÍNH (Section 5 — Simulation Settings)

| Parameter / Tham số | Symbol / Ký hiệu | Value (Paper) / Giá trị bài báo | Description / Mô tả |
|---------------------|------------------|--------------------------------|---------------------|
| Chunks / Số chunks | $L$ | 3 | Cross-fitting splits / Số đoạn chia cross-fitting |
| Projection vectors / Vector chiếu | $B$ | 1000 | Random frequencies for CCF / Tần số ngẫu nhiên cho CCF |
| Max lag / Trễ tối đa | $Q$ | 10 | Maximum temporal lag in statistic / Trễ thời gian lớn nhất trong thống kê |
| MC samples / Mẫu Monte Carlo | $M$ | 100 | Synthetic draws per conditioning point / Số bản sao sinh tại mỗi điểm điều kiện |
| Mixture components / Thành phần hỗn hợp | $G$ | CV from {1,3,5,7} | GMM components in MDN / Số thành phần GMM trong MDN |
| Significance / Mức ý nghĩa | $\alpha$ | 0.05 | Test level / Mức kiểm định |
| Hidden units / Nút ẩn | $U$ | 20 or 40 | MDN hidden layer width / Chiều tầng ẩn MDN |
| Adam iterations / Số vòng Adam | — | 6000 | Training steps / Số bước huấn luyện |
| Learning rate / Tốc độ học | — | 0.005 | Adam learning rate / Learning rate của Adam |

---

## 7. MEMBER 2'S SELECTED TEST SCENARIO — KỊCH BẢN TEST ĐƯỢC CHỌN (Lightweight Order-1 Test / Test bậc 1 nhẹ)

### English

**Chosen Configuration (Matches Paper's Table 2, Temperature):**
- **Data:** `data/7cityMonth.dat` — 7 cities in East China, monthly temperature, 45 years (540 months), deseasonalized (12-month seasonal component removed)
- **Shape:** $(T=540, d=7)$
- **Test:** Order-1 only (`test_lag = 1`)
- **Pipeline:** `real_cv(config, series)` → `real(config, series)` from `markov_test/REAL.py`
- **CV:** Automatically selects $k_{\text{forward}}, k_{\text{backward}} \in \{1,3,5,7\}$
- **Paper's Reported Result:** $p = 0.110$ → **Accept $H_0$** (consistent with order-1 Markov)

**Why This Scenario?**
- Single run for `test_lag = 1` (no loop over $k=1..12$, no 500 simulation reps)
- Data already available in repo
- Direct $(T, d)$ array interface → Member 3 can reuse pipeline unchanged for new domain

### Tiếng Việt

**Cấu hình được chọn (Khớp Bảng 2 bài báo, Temperature):**
- **Dữ liệu:** `data/7cityMonth.dat` — 7 thành phố Đông Trung Quốc, nhiệt độ hàng tháng, 45 năm (540 tháng), đã khử mùa vụ (bỏ thành phần mùa vụ 12 tháng)
- **Kích thước:** $(T=540, d=7)$
- **Test:** Chỉ bậc 1 (`test_lag = 1`)
- **Pipeline:** `real_cv(config, series)` → `real(config, series)` từ `markov_test/REAL.py`
- **CV:** Tự động chọn $k_{\text{forward}}, k_{\text{backward}} \in \{1,3,5,7\}$
- **Kết quả bài báo:** $p = 0.110$ → **Chấp nhận $H_0$** (phù hợp Markov bậc 1)

**Tại sao chọn kịch bản này?**
- Chạy 1 lần cho `test_lag = 1` (không lặp $k=1..12$, không lặp mô phỏng 500 lần)
- Dữ liệu đã có sẵn trong repo
- Giao diện mảng $(T, d)$ trực tiếp → Thành viên 3 tái dùng pipeline nguyên vẹn cho domain mới

---

## 8. REAL DATA APPLICATIONS — TABLE 2 REFERENCE / ỨNG DỤNG DỮ LIỆU THỰC TẾ — BẢNG 2 THAM CHIẾU (Section 6)

| Dataset / Bộ dữ liệu | $d$ | $T$ | $p$-value ($k=1$) | Conclusion / Kết luận ($\alpha=0.05$) |
|----------------------|-----|-----|-------------------|--------------------------------------|
| **Temperature** (7cityMonth.dat) | 7 | 528 | **0.110** | Accept $H_0$ ✓ / Chấp nhận $H_0$ ✓ |
| PM2.5 (Beijing, 74 stations) | 74 | 731 | 0.394 | Accept $H_0$ ✓ / Chấp nhận $H_0$ ✓ |
| OhioT1DM (Diabetes, $N=6$ patients) | 6+ | 1100 | — | Multi-trajectory extension / Mở rộng đa quỹ đạo |

**Member 2's Target Reproduction / Mục tiêu tái lập:** Temperature $p \approx 0.11$ (allowing small numerical differences due to TF version, random seed, Monte Carlo noise / cho phép chênh lệch nhỏ do phiên bản TF, random seed, nhiễu Monte Carlo).

---

## 9. INPUT / OUTPUT INTERFACE — PAPER vs. REPO CODE / GIAO DIỆN INPUT / OUTPUT — BÀI BÁO vs. REPO CODE GỐC

### Paper (Algorithm 1) / Bài báo (Algorithm 1)

| Component / Thành phần | Specification / Quy cách |
|------------------------|--------------------------|
| **Input Data** | $\{X_t\}_{t=1}^T$, $X_t \in \mathbb{R}^d$ |
| **Input Params** | $L, B, Q, M, G, \alpha$ |
| **Processing** | $L$ chunks, cross-fitting, MDN forward/backward, $M$ samples, $\hat{S}$, Bootstrap |
| **Output** | $\hat{S}, \hat{c}_\alpha$, decision; order $k$ if sequential |

### Original Repo Code (`markov_test/`) / Repo Code Gốc

| Component / Thành phần | Specification / Quy cách |
|------------------------|--------------------------|
| **Input Data** | `series` (2D numpy $(T, d)$) for `REAL.py`; simulated internally for `MDN_*_CV.py`; Python `list` of `[X, A]` pairs for `_core_test_fun.py` / OhioT1DM |
| **Input Params** | `config` (`Setting`): `test_lag`, `L`, `B`, `M`, `Q`, `lr`, `num_h`, `n_iter`, `cv_numk=[1,3,5,7]` |
| **Processing** | `real_cv()`/`simulate_cv()` for CV → `real()`/`simulate()` for test; manual `tf.GradientTape` + `tfp.distributions.MixtureSameFamily` + Adam |
| **Output** | Only `pValues` (not $\hat{S}$, $\hat{c}_\alpha$); $\alpha$ applied externally |

---

## 10. MEMBER 2'S REPRODUCTION ENVIRONMENT & KAGGLE MODULE / MÔI TRƯỜNG TÁI LẬP & MODULE KAGGLE

### Original Requirements (Repo README) / Yêu cầu gốc

- Python 3.6, NumPy 1.18.5, SciPy 1.5.4, Torch 1.0.0, TensorFlow 2.1.3, scikit-learn 0.23.2, `tensorflow_probability`

### Member 2's Solution (Kaggle-Compatible) / Giải pháp của Thành viên 2

| English | Tiếng Việt |
|---------|------------|
| **File:** `Thanh_vien_2_Thuc_nghiem/kaggle/markov_test_kaggle.py` | **File:** `Thanh_vien_2_Thuc_nghiem/kaggle/markov_test_kaggle.py` |
| **Pure TensorFlow 2.x** (`@tf.function`, `float64`, TF variables) | **TensorFlow 2.x thuần túy** (`@tf.function`, `float64`, biến TF) |
| **No `tensorflow_probability` or Keras version dependencies** | **Không phụ thuộc `tensorflow_probability` hay phiên bản Keras** |
| **Mathematically verified:** `|S_hat_diff| < 1e-10`, `|Sigma_q_diff| < 1e-10` vs. original `_core_test_fun.py` | **Đã verify toán học:** `|S_hat_diff| < 1e-10`, `|Sigma_q_diff| < 1e-10` so với `_core_test_fun.py` gốc |
| **Bug fixes:** Handles $d=1$ edge case, uses `scipy.linalg.eigh` for PSD sqrt (no complex errors) | **Sửa lỗi:** Xử lý trường hợp $d=1$, dùng `scipy.linalg.eigh` cho căn bậc 2 PSD (không lỗi số phức) |

### Standard Config for Member 3 Handoff / Cấu hình chuẩn bàn giao

```python
MarkovTestConfig(
    test_lag=1, chunks=3, n_proj=1000, n_gen=100, max_lag_q=10,
    lr=0.005, num_h=40, n_iter=6000, cv_numk=[1,3,5,7],
    bootstrap_reps=1000, alpha=0.05
)
```

---

## 11. SIMULATION RESULTS — VISUAL INTUITION (Stage 2) / KẾT QUẢ MÔ PHỎNG — TRỰC GIÁC TRỰC QUAN (Giai đoạn 2)

### Design / Thiết kế

Two VAR processes, $d=2, T=600$, burn-in 1000, noise $\mathcal{N}(0, 0.5 I_2)$ / Hai quá trình VAR, $d=2, T=600$, burn-in 1000, nhiễu $\mathcal{N}(0, 0.5 I_2)$

| Series / Chuỗi | Model / Mô hình | Spectral Radius / Bán kính phổ | Residual vs $X_{t-2}$ Correlation / Tương quan phần dư vs $X_{t-2}$ | 200-Seed Rejection Rate / Tỷ lệ bác bỏ 200 seeds | Conclusion / Kết luận |
|----------------|-----------------|-------------------------------|------------------------------------------------------------|-----------------------------------------------|----------------------|
| **1 (Markov)** | $X_t = A_1 X_{t-1} + \varepsilon_t$ | 0.6782 | $r \approx 0.007, p=0.86$ | **4.5%** (9/200) | Type I error controlled / Sai lầm loại I được kiểm soát |
| **2 (Non-Markov)** | $X_t = B_1 X_{t-1} + B_2 X_{t-2} + \varepsilon_t$ | 0.7935 | $r \approx -0.55, p<10^{-48}$ | **100%** (200/200) | Power = 1 / Lực kiểm định = 1 |

### Visual Intuition (Figure 2) / Trực giác hình ảnh (Hình 2)

| English | Tiếng Việt |
|---------|------------|
| Top row: Conditional density $X_t \mid X_{t-1}$ — looks similar for both | Hàng trên: Mật độ có điều kiện $X_t \mid X_{t-1}$ — trông giống nhau cho cả hai |
| Bottom row: Residual $e_t = X_t - \hat{X}_t(X_{t-1})$ vs $X_{t-2}$ — **Series 1: random scatter; Series 2: strong negative trend** | Hàng dưới: Phần dư $e_t = X_t - \hat{X}_t(X_{t-1})$ vs $X_{t-2}$ — **Chuỗi 1: tán xạ ngẫu nhiên; Chuỗi 2: xu hướng âm mạnh** |

---

## 12. STAGE 3 REPRODUCTION RESULTS / KẾT QUẢ TÁI LẬP GIAI ĐOẠN 3 (Member 2's Kaggle Runs)

| Scenario / Kịch bản | Data / Dữ liệu | $T, d$ | $k_{\text{fwd}}/k_{\text{bwd}}$ | $\hat{S} / \hat{c}_{0.05}$ | $p$-value | Decision / Quyết định | Matches Paper? / Khớp bài báo? |
|---------------------|----------------|--------|--------------------------------|---------------------------|-----------|----------------------|-------------------------------|
| **3A: Temperature** | `7cityMonth.dat` (deseasonalized) | 540, 7 | 7 / 7 | 3.4051 / 3.6793 | **0.203** | Accept $H_0$ / Chấp nhận $H_0$ | ✓ (Paper: 0.110) |
| **3B: VAR(3) Model 1** | Simulated, seed=0 | 500, 3 | 3 / 3 | 3.3048 / 3.1613 | **0.024** | Reject $H_0$ / Bác bỏ $H_0$ | ✓ (True order=3 / Bậc thực=3) |

**Note / Lưu ý:** Small $p$-value difference on Temperature (0.203 vs 0.110) is expected due to TF 2.21 vs 2.1.3, random seed, and Monte Carlo noise — **statistical decision identical** / Chênh lệch nhỏ do TF 2.21 vs 2.1.3, random seed, nhiễu Monte Carlo — **quyết định thống kê giống hệt nhau**.

---

## 13. STATISTICAL INTERPRETATION OF OUTPUTS / GIẢI THÍCH Ý NGHĨA THỐNG KÊ CỦA ĐẦU RA

| English | Tiếng Việt |
|---------|------------|
| **$\hat{S}$ (Test Statistic):** Maximum standardized deviation between empirical and synthetic CCFs across all $B=1000$ projections and lags $q=2..10$. Under $H_0$, only finite-sample noise; under $H_A$, systematic bias from omitted lags. | **$\hat{S}$ (Thống kê kiểm định):** Độ lệch chuẩn hóa tối đa giữa CCF thực nghiệm và giả lập trên tất cả $B=1000$ chiếu và trễ $q=2..10$. Dưới $H_0$: chỉ nhiễu mẫu hữu hạn; dưới $H_A$: sai lệch hệ thống do bỏ sót trễ. |
| **$\hat{c}_\alpha$ (Critical Value):** $(1-\alpha)$-quantile of bootstrap distribution. `VAR(1)`: $\hat{S} \approx 2.25 < 2.70$; `Temperature`: $3.41 < 3.68$; `VAR(2)`: $6.41 > 2.90$; `VAR(3)`: $3.30 > 3.16$. | **$\hat{c}_\alpha$ (Ngưỡng tới hạn):** Phân vị $(1-\alpha)$ của phân phối bootstrap. `VAR(1)`: $\hat{S} \approx 2.25 < 2.70$; `Temperature`: $3.41 < 3.68$; `VAR(2)`: $6.41 > 2.90$; `VAR(3)`: $3.30 > 3.16$. |
| **$p$-value:** Proportion of bootstrap stats $\ge |\hat{S}|$. Uniform on $U(0,1)$ under $H_0$ (empirical: mean 0.498, median 0.500). | **$p$-value:** Tỷ lệ bootstrap stat $\ge |\hat{S}|$. Phân bố đều $U(0,1)$ dưới $H_0$ (thực nghiệm: TB 0.498, trung vị 0.500). |
| **Type I Error:** 4.5% at $\alpha=5\%$ — well controlled. | **Sai lầm loại I:** 4.5% tại $\alpha=5\%$ — kiểm soát tốt. |
| **Power:** 100% for clear violations (VAR(2), VAR(3)). | **Lực kiểm định:** 100% cho vi phạm rõ rệt (VAR(2), VAR(3)). |

---

## 14. HANDOFF TO MEMBER 1 (THEORY & VISUAL EXAMPLES) / BÀN GIAO CHO THÀNH VIÊN 1 (LÝ THUYẾT & VÍ DỤ TRỰC QUAN)

### Provide / Cung cấp

| English | Tiếng Việt |
|---------|------------|
| 200-seed summary table (VAR(1) vs VAR(2)) | Bảng tóm tắt 200 seeds (VAR(1) vs VAR(2)) |
| Stage 3 reproduction results (Temperature, VAR(3)) | Kết quả tái lập Giai đoạn 3 (Temperature, VAR(3)) |
| Visual intuition: Figure 2 (conditional density match vs residual trend) | Trực giác hình ảnh: Hình 2 (mật độ điều kiện khớp vs xu hướng phần dư) |
| Bilingual reference: this document for theory explanation | Tài liệu song ngữ: file này để giải thích lý thuyết |

### Member 1 Uses For / Thành viên 1 sử dụng cho

| English | Tiếng Việt |
|---------|------------|
| Phase 2: Visual example of Markov vs non-Markov | Giai đoạn 2: Ví dụ trực quan Markov vs không Markov |
| Phase 3: Plain-language explanation of forward-backward generative testing | Giai đoạn 3: Giải thích ngôn ngữ tự nhiên cơ chế test sinh tiến-lùi |
| Phase 4: Final thesis editing & coherence | Giai đoạn 4: Biên tập và rà soát tính mạch lạc tiểu luận |

---

## 15. HANDOFF TO MEMBER 3 (NEW DOMAIN & COMPARISON) / BÀN GIAO CHO THÀNH VIÊN 3 (DOMAIN MỚI & SO SÁNH)

### Provide / Cung cấp

| English | Tiếng Việt |
|---------|------------|
| **Pipeline:** `markov_test_kaggle.py` with `MarkovTestConfig` class | **Pipeline:** `markov_test_kaggle.py` với class `MarkovTestConfig` |
| **Input Format:** `series` = numpy 2D array `(T, d)`, `float64`, no NaN/Inf, deseasonalized if needed | **Định dạng đầu vào:** `series` = mảng numpy 2D `(T, d)`, `float64`, không NaN/Inf, đã khử mùa vụ nếu cần |
| **Standard Config:** (see Section 10) | **Cấu hình chuẩn:** (xem Mục 10) |

### Usage / Cách sử dụng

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

### Reference Results for Comparison / Kết quả tham chiếu để so sánh

| Dataset / Bộ dữ liệu | $p$-value | Decision / Quyết định |
|----------------------|-----------|----------------------|
| Temperature (Paper) | 0.110 | Accept $H_0$ / Chấp nhận $H_0$ |
| Temperature (Repro) | 0.203 | Accept $H_0$ / Chấp nhận $H_0$ |
| VAR(3) seed=0 | 0.024 | Reject $H_0$ / Bác bỏ $H_0$ |

### Member 3 Delivers / Thành viên 3 giao

| English | Tiếng Việt |
|---------|------------|
| New domain $p$-value, decision, comparison table, interpretation | $p$-value domain mới, quyết định, bảng so sánh, diễn giải |

---

## 16. QUICK REFERENCE — FILE LOCATIONS IN REPO / TRA CỨU NHANH — VỊ TRÍ FILE

```
DS101_Thesis_GitHub/
├── Thanh_vien_2_Phan_cong/
│   ├── markov_test/                           # Original author repo / Repo gốc tác giả
│   │   ├── markov_test/REAL.py                # Core functions: real_cv, real / Hàm cốt lõi
│   │   ├── data/7cityMonth.dat                # Temperature data (540×7) / Dữ liệu Temperature
│   │   └── command.ls                         # Original run commands / Lệnh chạy gốc
│   ├── Thanh_vien_2_Thuc_nghiem/
│   │   ├── Bao_cao_Tong_hop_Thanh_vien_2.md   # Full 4-phase report / Báo cáo đầy đủ 4 giai đoạn
│   │   ├── data/
│   │   │   ├── stage2_var1_markov.npy         # VAR(1) series (600×2) / Chuỗi VAR(1)
│   │   │   ├── stage2_var2_nonmarkov.npy      # VAR(2) series (600×2) / Chuỗi VAR(2)
│   │   │   ├── stage3_temp_7city_deseasonalized.npy  # Temp (540×7)
│   │   │   └── stage3_var3_paper_seed0.npy    # VAR(3) (500×3)
│   │   ├── figures/                           # 4 PNGs: trajectories, intuition, temp, 200-seeds
│   │   ├── kaggle/
│   │   │   ├── markov_test_kaggle.py          # SELF-CONTAINED TF 2.x MODULE / MODULE TF 2.x TUÂN HOÀN
│   │   │   ├── run_all_stages_kaggle.py       # Full pipeline script / Script pipeline đầy đủ
│   │   │   └── kaggle_markov_test_tv2.ipynb   # Kaggle notebook
│   │   └── scripts/test_local_pipeline.py     # Verification: math equivalence < 1e-10 / Verify tương đương toán học
│   └── Zhou_2023_Paper_Merged_Scope.md        # This file / File này
```

---

## 17. TL;DR — MEMBER 2'S SCOPE IN ONE PARAGRAPH / TÓM TẮT PHẠM VI

### English

**Member 2 delivers:** A verified, self-contained TensorFlow 2.x implementation of the Zhou et al. (2023) order-1 Markov test using doubly-robust MDN forward/backward generators. The lightweight scenario runs `real_cv → real` on the Temperature dataset (`7cityMonth.dat`, 540×7) reproducing the paper's "accept $H_0$" conclusion ($p \approx 0.2$ vs paper's 0.11). The module `markov_test_kaggle.py` exposes a clean `MarkovTestConfig` + `run_real_cv` + `run_real_test` API accepting a `(T, d)` numpy array, with all paper hyperparameters ($L=3, B=1000, M=100, Q=10, \text{CV } G \in \{1,3,5,7\}$) as defaults. Member 3 only needs to preprocess their domain data to a clean `(T, d)` float64 array and call the three functions. Member 1 receives the simulation evidence (VAR(1) Type I = 4.5%, VAR(2) Power = 100%) and visual intuition (residuals vs $X_{t-2}$) for thesis exposition.

### Tiếng Việt

**Thành viên 2 giao:** Một triển khai TensorFlow 2.x tự chứa, đã verify, của bài kiểm định Markov bậc 1 Zhou et al. (2023) dùng bộ sinh MDN tiến-lùi song trùng bền vững. Kịch bản nhẹ chạy `real_cv → real` trên Temperature (`7cityMonth.dat`, 540×7) tái lập kết luận "chấp nhận $H_0$" của bài báo ($p \approx 0.2$ vs 0.11 của paper). Module `markov_test_kaggle.py` cung cấp API sạch `MarkovTestConfig` + `run_real_cv` + `run_real_test` nhận mảng numpy `(T, d)`, với toàn bộ siêu tham số bài báo ($L=3, B=1000, M=100, Q=10, \text{CV } G \in \{1,3,5,7\}$) làm mặc định. Thành viên 3 chỉ cần tiền xử lý dữ liệu domain mới thành mảng `(T, d)` float64 sạch và gọi 3 hàm. Thành viên 1 nhận bằng chứng mô phỏng (VAR(1) loại I = 4.5%, VAR(2) lực = 100%) và trực giác hình ảnh (phần dư vs $X_{t-2}$) cho phần trình bày tiểu luận.

---

*File này hợp nhất: **Paper PDF (tiếng Anh)** + **Tài liệu song ngữ** + **Hướng dẫn Scope** → thành **một tài liệu duy nhất** trình bày dạng: **Tiêu đề + Nội dung tiếng Anh + Nội dung tiếng Việt** cho từng mục, tập trung chính xác vào phạm vi Thành viên 2.*