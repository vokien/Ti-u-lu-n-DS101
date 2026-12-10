# BÁO CÁO TỔNG HỢP 4 GIAI ĐOẠN - THÀNH VIÊN 2: CHỐT SCOPE, MINH HỌA TRỰC QUAN VÀ TÁI LẬP KIỂM ĐỊNH MARKOV BẬC 1 (ZHOU ET AL., 2023)

| Hạng mục | Thông tin chi tiết |
| :--- | :--- |
| **Phạm vi thực hiện** | Thành viên 2 - Hoàn thiện trọn vẹn Giai đoạn 1, 2, 3 và 4 theo phân công nhóm (tách bạch hoàn toàn phần Domain mới của Thành viên 3). |
| **Bài báo tham chiếu** | Zhou, Y., Shi, C., Li, L., & Yao, Q. (2023). *Testing for the Markov property in time series via deep conditional generative learning*. JRSSB, 85(4), 1204-1222. |
| **Mã nguồn đối chiếu** | `https://github.com/yunzhe-zhou/markov_test` (bản cục bộ tại `Tiểu luận/markov_test/`) |
| **Môi trường tái lập** | Kaggle CPU Kernel (`TensorFlow 2.21.0`, `@tf.function float64`) với cấu hình chuẩn tác giả: `test_lag = 1, L = 3, B = 1000, M = 100, Q = 10, lr = 0.005, n_iter = 6000, cv_numk = [1, 3, 5, 7]`. |
| **Dữ liệu tổng hợp** | [`data/results_200_seeds_merged.csv`](./data/results_200_seeds_merged.csv) (400 dòng cho 200 seeds `VAR(1)` và `VAR(2)`), [`data/results_stage3_summary.json`](./data/results_stage3_summary.json) (2 kịch bản Chặng 3). |

---

## Phần 1. Giai đoạn 1 - Chốt Scope, Ý tưởng bài toán và Kịch bản Repo gốc

### 1.1. Ý tưởng chung và Động lực phân rã xác suất

Trục xuyên suốt của tiểu luận xuất phát từ câu hỏi nền tảng: *"Tính chất Markov là nền tảng giúp đơn giản hóa suy luận chuỗi thời gian trong Học máy xác suất, nhưng trên thực tế, làm sao ta biết giả thiết này có tồn tại trong dữ liệu nhiều chiều hay không?"*

Một chuỗi thời gian dài $(X_1, X_2, \dots, X_T)$ bình thường rất khó tính toán vì mỗi bước sau $X_t$ phụ thuộc vào toàn bộ quá khứ $(X_1, \dots, X_{t-1})$:

$$P(X_1, X_2, \dots, X_T) = P(X_1) \prod_{t=2}^{T} P(X_t \mid X_1, \dots, X_{t-1})$$

Khi áp đặt giả thiết tính chất Markov bậc 1 ($X_t$ chỉ phụ thuộc vào $X_{t-1}$), ta rút gọn được cả chuỗi dài thành tích các bước chuyển tiếp ngắn:

$$P(X_1, X_2, \dots, X_T) = P(X_1) \prod_{t=2}^{T} P(X_t \mid X_{t-1})$$

Phép rút gọn này giúp bài toán suy luận chuỗi thời gian trở nên tính toán được (*tractable*). Tuy nhiên, trước khi dùng công thức rút gọn trên, cần kiểm định xem dữ liệu thực tế có thực sự thỏa mãn tính chất Markov bậc 1 hay không.

### 1.2. Hạn chế của phương pháp cổ điển (Lời nguyền chiều)

- **Suy giảm độ chính xác ở chiều cao:** Các phép kiểm định phi tham số cổ điển như làm mượt hạt nhân (*kernel smoothers*) hay hồi quy đa thức cục bộ (*LPRs*, Chen & Hong, 2012) suy giảm độ chính xác nghiêm trọng khi số chiều $d$ tăng từ trung bình đến cao.
- **Nguyên nhân (Curse of Dimensionality):** Khi số chiều $d$ tăng cao, các điểm dữ liệu bị trải rộng và trở nên thưa thớt trong không gian nhiều chiều; vùng lân cận bán kính $h$ quanh mỗi điểm không còn đủ mẫu để tính trung bình cục bộ chính xác.
- **Hệ quả:** Phóng đại sai lầm loại I (bác bỏ nhầm chuỗi Markov bậc 1 khi nó đúng) hoặc lực kiểm định thấp (bỏ sót chuỗi vi phạm tính chất Markov). Phương pháp rừng ngẫu nhiên định lượng (*QRF*, Shi et al., 2020) cho học tăng cường cũng không kiểm soát được sai lầm loại I trên chuỗi thời gian.

### 1.3. Bảng chốt phạm vi nội dung bài báo (Zhou et al., 2023)

Bám sát định hướng của nhóm (chỉ kiểm định tính chất Markov bậc 1, bỏ qua các định lý và thuật toán chọn bậc phức tạp), phạm vi lý thuyết được chốt gọn như sau:

| Nội dung giữ lại (Trọng tâm Scope) | Nội dung lược bỏ (Ngoài Scope) |
| :--- | :--- |
| - Phát biểu giả thuyết kiểm định Markov bậc 1 ($H_0$ đối đầu $H_A$).<br>- Trực giác sử dụng mạng nơ-ron sinh MDN học cách tạo dữ liệu giả lập từ hiện tại $X_t$ (kết hợp bộ sinh tiến và lùi) rồi so sánh với phân phối thực tế.<br>- Quy trình 5 bước của phép kiểm định (Algorithm 1 ở bậc 1) ở mức khái quát và ý nghĩa các siêu tham số chính. | - Các chứng minh định lý phức tạp (Định lý 1, Định lý 2, cận trên sai số xấp xỉ MDN, Định lý giới hạn trung tâm Martingale, điều kiện metric entropy).<br>- Khai triển chi tiết các công thức hàm đặc trưng có điều kiện CCF và ma trận hiệp phương sai (Equations 2-13).<br>- Thuật toán kiểm định tuần tự chọn bậc $k > 1$ và so sánh chuyên sâu toàn bộ các mô hình trong Bảng 1 & Bảng 2 của bài báo. |

### 1.4. Phát biểu bài toán kiểm định, Trực giác MDN và Quy trình 5 bước

Xét chuỗi thời gian $d$-chiều dừng chặt $X_t$ với toàn bộ lịch sử quan sát đến thời điểm $t$ là $I_t = \{X_t, X_{t-1}, \dots\}$. Với mọi $x \in \mathbb{R}^d$ và mọi $t > 0$, cặp giả thuyết kiểm định Markov bậc 1 được phát biểu:

$$H_0: P(X_{t+1} \le x \mid I_t) = P(X_{t+1} \le x \mid X_t)$$

$$H_A: P(X_{t+1} \le x \mid I_t) \neq P(X_{t+1} \le x \mid X_t)$$

- **Mô hình sinh Mixture Density Network (MDN):** Kết hợp mạng nơ-ron sâu (DNN) và mô hình hỗn hợp Gaussian (GMM) để học phân phối có điều kiện nhiều chiều (phân rã lần lượt từng chiều theo quy tắc dây chuyền xác suất).
- **Cơ chế kết hợp tiến - lùi (Doubly Robust):** Kết hợp đồng thời bộ sinh tiến ($X_t$ theo $X_{t-1}$) và bộ sinh lùi ($X_{t-1}$ theo $X_t$) nhằm triệt tiêu sai số thiên vị khi dùng mạng nơ-ron thay cho công thức xác suất cổ điển.
- **Quy trình 5 bước khái quát (Algorithm 1 ở bậc 1):**
  1. **Bước 1 (Chia mẫu / Cross-fitting):** Chia chuỗi độ dài $T$ thành $L$ đoạn không giao nhau; dùng các đoạn đầu để huấn luyện và giữ đoạn kế tiếp làm tập kiểm tra độc lập nhằm tránh overfitting.
  2. **Bước 2 (Huấn luyện & Sinh mẫu giả lập):** Huấn luyện hai mạng MDN tiến và lùi, sau đó sinh $M$ bản sao quan sát $d$ chiều tại mỗi điểm điều kiện trên đoạn kiểm tra.
  3. **Bước 3 (Tính thống kê sai lệch):** So sánh dữ liệu giả lập với dữ liệu thực tế qua hàm đặc trưng có điều kiện (CCF) trên $B$ cặp vector tần số ngẫu nhiên và độ trễ đến $Q$ để thu được thống kê tổng hợp $\hat{S}$.
  4. **Bước 4 (Bootstrap tìm ngưỡng):** Dùng *High-dimensional Multiplier Bootstrap* để xác định ngưỡng tới hạn $\hat{c}_\alpha$ (hoặc $p$-value) ứng với mức ý nghĩa $\alpha$.
  5. **Bước 5 (Kết luận):** Nếu $\hat{S} \le \hat{c}_\alpha$ (tương đương $p\text{-value} > \alpha$, với $\alpha = 0{,}05$) thì chấp nhận $H_0$; ngược lại bác bỏ $H_0$.

### 1.5. Đối chiếu Repo gốc (`markov_test`), chốt kịch bản mẫu và chuẩn bàn giao

Trong thư mục `Tiểu luận/markov_test/`, repo chứa 2 nhánh hàm cho 2 bối cảnh khác nhau:

| Nhánh mã nguồn | Tập tin & Hàm chính | Phạm vi sử dụng |
| :--- | :--- | :--- |
| **Nhánh MDN (Đúng bài báo Zhou et al., 2023)** | `markov_test/REAL.py` (`real_cv`, `real`); `MDN_VAR_CV.py`, `MDN_SHRED_CV.py`, `MDN_MARCH_CV.py` (`simulate_cv`, `simulate`); `mdn_*_run_cv.py` | Kiểm định tính chất Markov bằng mạng sinh MDN tiến-lùi cho chuỗi thời gian đơn hoặc mô phỏng. Đây là nhánh dùng cho tiểu luận. |
| **Nhánh QRF / MDP đa quỹ đạo (Kế thừa)** | `markov_test/_core_test_fun.py` (`test`, `selectOrder`) | Dùng Random Forests cho bài toán MDP nhiều quỹ đạo dạng `[X, A]`. Không sử dụng cho phần mô hình sinh MDN. |

Bảng đối chiếu Input - Processing - Output giữa Algorithm 1 và code thực tế trong `markov_test/`:

| Thành phần | Chuẩn Bài báo (Algorithm 1 & Sec 3-5) | Thực tế trong Repo Code (`markov_test/`) |
| :--- | :--- | :--- |
| **Input: Dữ liệu** | Chuỗi thời gian $\{X_t\}$ độ dài $T$, số chiều $d$. | - `REAL.py` (`real_cv`, `real`): Nhận mảng NumPy 2D `series` shape `(T, d)` (như `7cityMonth.dat` shape `(540, 7)`).<br>- `MDN_*_CV.py`: Tự sinh chuỗi mô phỏng nội bộ từ `seed` và `config`.<br>- `_core_test_fun.py` & `mdn_real3_run_cv.py`: Dùng Python `list` dài $N$ gồm cặp `[X, A]`, không dùng mảng 3D `[N, T, d]`. |
| **Input: Siêu tham số** | $L = 3, B = 1000, M = 100, Q = 10$; $G$ chọn qua Cross-Validation; $\alpha = 0{,}05$. | Truyền qua `config` (`Setting`): `test_lag = 1`, `L = 3`, `B = 1000` (riêng `_core_test_fun.py` mặc định `B = 200`), `M = 100`, `Q = 10`, `lr = 0.005`, `num_h` (20 hoặc 40), `n_iter` (6000), `cv_numk = [1, 3, 5, 7]`. Lưu ý: `real()`, `simulate()` và `test()` không nhận tham số `alpha`. |
| **Processing** | Chia $L$ đoạn, huấn luyện MDN tiến-lùi, sinh $M$ mẫu giả lập, tính $\hat{S}$ và bootstrap ngưỡng. | 1. Chạy `real_cv` / `simulate_cv` chọn `(k_forward, k_backward)`.<br>2. Chia $L$ đoạn, huấn luyện MDN tiến và lùi lần lượt từng chiều $1..d$, sinh $M$ mẫu giả lập.<br>3. Tính thống kê $S$ và gọi `bootstrap_p_value` để quy đổi ra `pValues`. |
| **Output** | Thống kê $\hat{S}$, ngưỡng tới hạn $\hat{c}_\alpha$, kết luận bác bỏ nếu $\hat{S} > \hat{c}_\alpha$. | - `real()`, `simulate()` và `test()` chỉ trả về duy nhất `pValues`.<br>- Việc so sánh `pValues` với $\alpha = 0{,}05$ thực hiện ở ngoài hàm. |

- **Kịch bản test bậc 1 gọn nhẹ nhất được chốt:** Bộ dữ liệu `Temperature` (`data/7cityMonth.dat`, shape `(540, 7)`, đã khử mùa vụ 12 tháng theo `mdn_real1_run_cv.py`) chạy tuần tự `real_cv(config, series)` rồi `real(config, series)` với `config.test_lag = 1` (bổ sung đối chứng với kịch bản mô phỏng `VAR(3)` trong bài báo ở Chặng 3).
- **Chuẩn Input và Pipeline bàn giao cho Thành viên 3 (Domain mới):** Mảng NumPy 2D `series` shape `(T, d)` (các hàng là $T$ mốc thời gian liên tiếp, các cột là $d$ biến liên tục đã làm sạch); giữ nguyên cấu hình `test_lag=1, L=3, B=1000, M=100, Q=10, lr=0.005, num_h=40, n_iter=6000, cv_numk=[1, 3, 5, 7]`, chạy `real_cv` rồi `real` để thu về `p-value`.

---

## Phần 2. Giai đoạn 2 - Ví dụ minh họa trực quan kiểm định Markov bậc 1

### 2.1. Thiết kế 2 chuỗi dữ liệu mô phỏng ($d = 2, T = 600$)

Để minh họa trực quan câu hỏi *"Liệu tương lai $X_t$ có độc lập với quá khứ xa $X_{t-2}$ khi đã biết hiện tại $X_{t-1}$ hay không?"*, tôi mô phỏng hai chuỗi vector 2 chiều ($T = 600$, bỏ 1.000 bước burn-in đầu để chuỗi đạt trạng thái dừng, nhiễu chuẩn $\varepsilon_t \stackrel{\text{iid}}{\sim} \mathcal{N}(0, 0{,}5 I_2)$):

1. **Chuỗi 1 - `VAR(1)` (Thỏa mãn $H_0$: Tính chất Markov bậc 1 đúng):**
   $$X_t = A_1 X_{t-1} + \varepsilon_t, \qquad A_1 = \begin{bmatrix} 0{,}7 & -0{,}2 \\ 0{,}2 & 0{,}6 \end{bmatrix}$$
   Bán kính phổ $\rho(A_1) = 0{,}6782 < 1$ (dừng chặt). Mọi ảnh hưởng từ quá khứ lên $X_t$ đều đi hoàn toàn qua $X_{t-1}$.

2. **Chuỗi 2 - `VAR(2)` (Vi phạm $H_0$: Phụ thuộc trực tiếp vào $X_{t-2}$):**
   $$X_t = B_1 X_{t-1} + B_2 X_{t-2} + \varepsilon_t, \qquad B_1 = \begin{bmatrix} 0{,}25 & -0{,}1 \\ 0{,}1 & 0{,}25 \end{bmatrix}, \quad B_2 = \begin{bmatrix} -0{,}55 & 0{,}2 \\ -0{,}2 & -0{,}55 \end{bmatrix}$$
   Bán kính phổ của ma trận bạn đồng hành là $\rho = 0{,}7935 < 1$ (dừng chặt), nhưng ma trận hệ số trễ bậc 2 ($B_2$) có biên độ lớn, tạo phụ thuộc trực tiếp vào $X_{t-2}$ ngay cả khi đã biết $X_{t-1}$.

![Quỹ đạo 150 bước đầu của Chuỗi 1 VAR(1) và Chuỗi 2 VAR(2)](./figures/fig1_stage2_trajectories.png)

### 2.2. Trực giác so sánh mẫu sinh và kết quả 200 seeds trên Kaggle

![Minh họa trực quan phân phối sinh từ X_{t-1} và phần dư theo X_{t-2}](./figures/fig2_stage2_markov_intuition.png)

- **Trực giác phần dư (`seed = 2026`):** Trên lát cắt biên $X_t \mid X_{t-1}$ (hàng trên Hình 2), phân bố sinh từ $X_{t-1}$ và thực tế đều trông khớp nhau ở cả hai chuỗi. Tuy nhiên, khi xét phần dư $e_t = X_t - \hat{X}_t(X_{t-1})$ theo quá khứ $X_{t-2}$ (hàng dưới Hình 2):
  - **Chuỗi 1 (`VAR(1)`):** Phần dư phân tán ngẫu nhiên quanh 0, không tương quan với $X_{t-2}$ (chiều 1: $r = 0{,}0071, p = 0{,}8631$; chiều 2: $r = -0{,}0257, p = 0{,}5304$).
  - **Chuỗi 2 (`VAR(2)`):** Phần dư có xu hướng nghịch chiều rất mạnh theo $X_{t-2}$ (chiều 1: $r = -0{,}5478, p = 3{,}89 \times 10^{-48}$; chiều 2: $r = -0{,}5622, p = 3{,}90 \times 10^{-51}$), chứng tỏ điều kiện hóa chỉ trên $X_{t-1}$ đã bỏ sót thông tin từ $X_{t-2}$.
- **Kết quả kiểm định MDN qua 200 seeds độc lập trên Kaggle (`alpha = 0,05`):**
  - **`VAR(1)`:** Tỷ lệ bác bỏ thực nghiệm đạt **`4,5%`** (`9/200` seeds), kiểm soát chặt sai lầm loại I quanh mức danh nghĩa $5\%$; $p$-value trung bình $0{,}4979 \pm 0{,}2667$ (trung vị $0{,}4995$, IQR $[0{,}2785 - 0{,}7245]$, $\min = 0{,}008$, $\max = 0{,}996$).
  - **`VAR(2)`:** Lực kiểm định đạt **`100,0%`** (`200/200` seeds bác bỏ $H_0$, toàn bộ 200 seeds đều đạt $p = 0{,}0000$).

| Chỉ số đánh giá (Giai đoạn 2) | Chuỗi 1: `VAR(1)` ($T = 600, d = 2$) | Chuỗi 2: `VAR(2)` ($T = 600, d = 2$) |
| :--- | :--- | :--- |
| Bán kính phổ dừng | `0.6782` ($< 1$) | `0.7935` ($< 1$) |
| MSE hồi quy 1-bước (`seed = 2026`) | `0.5089` ($R^2 = 0{,}4874,\ 0{,}3560$) | `0.7947` ($R^2 = 0{,}0338,\ 0{,}0377$) |
| Tương quan phần dư vs. $X_{t-2}$ (C1 / C2) | `0.0071` ($p=0{,}8631$) / `-0.0257` ($p=0{,}5304$) | `-0.5478` ($p=3{,}89\times 10^{-48}$) / `-0.5622` ($p=3{,}90\times 10^{-51}$) |
| Kiểm thử lõi thống kê (`_parametric_var1_ccf_test` cục bộ) | `p = 0.4440` ($> 0{,}05$, Chấp nhận $H_0$) | `p = 0.0000` ($\le 0{,}05$, Bác bỏ $H_0$) |
| Số thành phần MDN (`k_fwd` / `k_bwd`, 200 seeds) | `k_fwd`: `{1: 5, 3: 53, 5: 68, 7: 74}`<br>`k_bwd`: `{1: 7, 3: 49, 5: 71, 7: 73}` | `k_fwd`: `{1: 11, 3: 51, 5: 64, 7: 74}`<br>`k_bwd`: `{1: 14, 3: 55, 5: 60, 7: 71}` |
| Thống kê MDN $\hat{S}$ / $\hat{c}_{0{,}05}$ (TB 200 seeds) | `2.2527` / `2.7036` | `6.4051` / `2.9045` |
| MDN $p$-value (TB $\pm$ ĐLC; Trung vị [IQR]) | `0.4979 ± 0.2667`; `0.4995` [`0.2785 - 0.7245`] | `0.0000 ± 0.0000`; `0.0000` [`0.0000 - 0.0000`] |
| Thời gian TB mỗi seed (CV / Test) | `125.54s` / `104.90s` | `127.29s` / `105.16s` |
| **Tỷ lệ bác bỏ $H_0$ (200 seeds) & Kết luận** | **`4.5%` (`9/200`)** - Chấp nhận $H_0$ (Sai lầm loại I ổn định) | **`100.0%` (`200/200`)** - Bác bỏ $H_0$ (Lực kiểm định 100%) |

![Tổng hợp phân phối p-value và tỷ lệ bác bỏ trên 200 seeds Kaggle](./figures/fig6_kaggle_200_seeds_results.png)

---

## Phần 3. Giai đoạn 3 - Xử lý môi trường và Tái lập code bài báo gốc (`markov_test`)

### 3.1. Xử lý tương thích môi trường và kiểm chứng lõi thống kê

- **Vấn đề thư viện kế thừa:** Repo gốc yêu cầu `Python 3.6`, `tensorflow 2.1.3`, `scikit-learn 0.23.2` và `tensorflow_probability`. Trên `scikit-learn` mới, file `_QRF.py` lỗi `ModuleNotFoundError: No module named 'sklearn.ensemble.forest'` (dù nhánh QRF không dùng cho MDN). Ngoài ra hàm `real()` gốc có lỗi biến `x_fake_ls_new` chưa khởi tạo khi `x_dims == 1`.
- **Giải pháp triển khai ([`kaggle/markov_test_kaggle.py`](./kaggle/markov_test_kaggle.py)):** Cài đặt lại mạng MDN 1 tầng ẩn và quy tắc dây chuyền đa chiều bằng biến thuần TensorFlow 2.x (`float64`) biên dịch đồ thị `@tf.function`, thay `scipy.linalg.sqrtm` bằng phân rã trị riêng đối xứng `scipy.linalg.eigh` (cắt ngưỡng $\ge 0$) để loại bỏ sai số phần ảo, đồng thời vá lỗi biên $d = 1$.
- **Kiểm chứng tương đương toán học:** Kiểm thử đơn vị trên Python 3.14 (`scripts/test_local_pipeline.py`) so sánh trực tiếp `compute_s_hat` và `compute_sigma_q` với `S_hat` và `Sigma_q` trích từ `markov_test/_core_test_fun.py` cho sai số tuyệt đối lớn nhất bằng **`0.00e+00`** trên cả hai hàm.

### 3.2. Kết quả tái lập 2 kịch bản mẫu của tác giả trên Kaggle (`test_lag = 1`)

![Dữ liệu nhiệt độ 7 thành phố Đông Trung Quốc trước và sau khi khử mùa vụ 12 tháng](./figures/fig3_stage3_temp_7city.png)

- **Kịch bản 3A - `Temperature` (`data/7cityMonth.dat`, $T = 540, d = 7, \text{num\_h} = 40$):** Khử mùa vụ 12 tháng theo đúng `mdn_real1_run_cv.py` (45 năm, 0 NaN; bài báo báo cáo cỡ mẫu $T = 528$ trong khi file dữ liệu trong repo có 540 dòng, độ lệch chuẩn sau khử mùa vụ từ `1.1429` đến `1.2650`). Chạy trên Kaggle chọn `k_forward = 7`, `k_backward = 7`, thu được $\hat{S} = 3{,}4051 \le \hat{c}_{0{,}05} = 3{,}6793$, `p-value = 0.203` ($> 0{,}05$) $\implies$ **Chấp nhận $H_0$** (thời gian `740.17s`, gồm `424.40s` CV và `315.73s` test). Kết luận khớp hoàn toàn với Bảng 2 của bài báo (`p = 0.110`; chênh lệch trị số nhỏ hợp lý do khác runtime `TF 2.21.0` so với `TF 2.1.3` + `tensorflow_probability` và nhiễu lấy mẫu Monte Carlo).
- **Kịch bản 3B - `Model 1 VAR(3)` (`seed = 0, T = 500, d = 3, num_h = 20`):** Tái lập chính xác hàm `generate_time_series` của `MDN_VAR_CV.py` (bán kính phổ $\rho = 0{,}8402 < 1$; phần dư 1-bước tương quan mạnh với $X_{t-2}$: $r = -0{,}3655, -0{,}3305, -0{,}3571$, đều có $p < 10^{-13}$). Chạy trên Kaggle chọn `k_forward = 3`, `k_backward = 3`, thu được $\hat{S} = 3{,}3048 > \hat{c}_{0{,}05} = 3{,}1613$, `p-value = 0.024` ($\le 0{,}05$) $\implies$ **Bác bỏ $H_0$** (thời gian `275.00s`, gồm `158.31s` CV và `116.64s` test), phát hiện đúng chuỗi vi phạm Markov bậc 1.

| Kịch bản Chặng 3 (`test_lag = 1`) | Tham chiếu Bài báo | `k_fwd / k_bwd` | $\hat{S} / \hat{c}_{0{,}05}$ (Kaggle) | `p-value` | Kết luận (`alpha = 0,05`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **3A: `Temperature` (`7cityMonth.dat`, $T=540, d=7$)** | `p = 0.110` (Bảng 2, $k=1$) | `7 / 7` | `3.4051` / `3.6793` | **`0.203`** | Chấp nhận $H_0$ (Khớp bài báo) |
| **3B: `Model 1 VAR(3)` (`seed=0`, $T=500, d=3$)** | Bác bỏ $H_0$ ($K = 3 > 1$) | `3 / 3` | `3.3048` / `3.1613` | **`0.024`** | Bác bỏ $H_0$ (Đúng bậc 3) |

---

## Phần 4. Giai đoạn 4 - Ý nghĩa thống kê kết quả Paper gốc và Điểm bàn giao

### 4.1. Giải thích ý nghĩa thống kê của các đầu ra kiểm định

- **Thống kê kiểm định $\hat{S}$ và Ngưỡng tới hạn $\hat{c}_\alpha$:** $\hat{S}$ đo lường mức sai lệch lớn nhất (chuẩn vô cùng trên lưới $B = 1000$ vector chiếu ngẫu nhiên và các trễ $q = 1..10$) giữa phân phối thực tế và phân phối giả lập từ giả thiết Markov bậc 1. Nếu dữ liệu thực sự là Markov bậc 1, $\hat{S}$ chỉ dao động do nhiễu hữu hạn và nằm dưới ngưỡng tới hạn $\hat{c}_\alpha$ từ Multiplier Bootstrap (ví dụ `VAR(1)`: TB $2{,}2527 < 2{,}7036$; `Temperature`: $3{,}4051 \le 3{,}6793$). Ngược lại, khi tồn tại phụ thuộc bậc cao hơn 1, thành phần sai lệch hệ thống đẩy $\hat{S}$ vượt qua $\hat{c}_\alpha$ (ví dụ `VAR(2)`: TB $6{,}4051 > 2{,}9045$; `VAR(3)`: $3{,}3048 > 3{,}1613$).
- **Giá trị $p$-value, Sai lầm loại I và Lực kiểm định:**
  - *Dưới $H_0$ đúng (`VAR(1)` 200 seeds):* Phân phối $p$-value trải đều gần chuẩn đều $U(0, 1)$ (trung bình `0.4979`, trung vị `0.4995`, IQR `[0.2785 - 0.7245]`), dẫn đến tỷ lệ bác bỏ nhầm (sai lầm loại I) là **`4.5%`**, khớp sát mức ý nghĩa thiết kế $\alpha = 5\%$.
  - *Dưới $H_A$ đúng (`VAR(2)` 200 seeds và `VAR(3)`):* $p$-value co cụm sát `0` (`VAR(2)` đạt $200/200$ seeds bác bỏ $H_0$, lực kiểm định $100\%$; `VAR(3)` `seed=0` đạt `p = 0.024 <= 0.05`).
- **Vai trò của Cross-Validation (`k_forward, k_backward`) và giới hạn sai lệch khi tái lập:** Độ rộng hỗn hợp Gaussian $G \in \{1, 3, 5, 7\}$ được chọn tự động qua CV để cân bằng giữa độ linh hoạt khớp phân phối có điều kiện (như $k = 7$ trên dữ liệu đa biến thực tế 7 chiều `7cityMonth.dat`) và tránh overfitting trên chuỗi ngắn ($T \approx 500$). Khi chạy trên runtime mới (`TF 2.21.0`), thay đổi nhỏ ở bộ sinh số ngẫu nhiên hoặc lịch sử tối ưu hóa Adam làm dịch trị số $p$-value cục bộ (`0.203` vs `0.110` trên `7cityMonth.dat`), nhưng vẫn bảo toàn quyết định thống kê nhất quán với bài báo.

### 4.2. Điểm bàn giao phối hợp với Thành viên 1 và Thành viên 3

- **Bàn giao cho Thành viên 1 (Lý thuyết & Biên tập tổng thể):** Cung cấp bảng kết quả 200 seeds (`VAR(1)` vs `VAR(2)`), cặp kết quả tái lập paper (`Temperature` và `VAR(3)`) cùng trực giác hai pha (so sánh lát cắt $X_t \mid X_{t-1}$ và đối chiếu phần dư với $X_{t-2}$ trong Hình 2) để ghép mạch lạc với phần mô hình hóa chuỗi Markov và filtering từ video.
- **Bàn giao cho Thành viên 3 (Domain mới & Đối chiếu kết quả):** Cung cấp chuẩn input 2D `(T, d)` đã làm sạch (Mục 1.5), module [`kaggle/markov_test_kaggle.py`](./kaggle/markov_test_kaggle.py) đã vá tương thích `TF 2.x` và bộ cấu hình chuẩn (`test_lag=1, L=3, B=1000, M=100, Q=10, lr=0.005, num_h=40, n_iter=6000, cv_numk=[1, 3, 5, 7]`) để Thành viên 3 tự tiền xử lý dữ liệu Domain mới, chạy kiểm định bậc 1 và đối chiếu kết quả thực nghiệm với kết quả paper gốc ở Phần 3.
