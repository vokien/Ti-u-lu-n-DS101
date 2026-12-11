# Diễn giải Kết quả Thực nghiệm — Domain Cloud / Big Data Telemetry (Thành viên 3)

## 1. Tóm tắt kết quả chạy thực nghiệm (Mức ý nghĩa $\alpha = 0.05$)

Dữ liệu đầu vào gồm 2 chuỗi thời gian đa chiều đã làm sạch và chuẩn hóa Z-score (`shape = (600, 4)`, `dtype = float64`, không NaN/Inf, đạt kiểm định dừng ADF với $p < 0.001$ trên cả 8/8 cột). Kiểm định được chạy trên **pipeline TensorFlow 2.x MDN của Thành viên 2** ([markov_test_kaggle.py](../../Thanh_vien_2_Phan_cong/Thanh_vien_2_Thuc_nghiem/kaggle/markov_test_kaggle.py)) với cấu hình chuẩn bài báo (`test_lag=1, L=3, B=1000, M=100, Q=10, num_h=40, n_iter=6000, cv_numk=[1,3,5,7], bootstrap=1000`) trên Google Colab ([results.json](../Experiments/results.json)), kèm kết quả kiểm tra thêm bằng lõi Doubly Robust tại máy ([results_local_core_check.json](../Experiments/results_local_core_check.json)):

| Kịch bản dữ liệu | Phương pháp / Bộ sinh | $k_{\text{fwd}} / k_{\text{bwd}}$ | $\hat{S}$ | Ngưỡng $\hat{c}_{0.05}$ | $p$-value | Kết luận ($\alpha=0.05$) | Đúng kỳ vọng? |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: |
| **`Cloud_Markov1_Stateless`** ($H_0$ đúng) | **TF 2.x MDN (TV2)** | `3 / 5` | **2.6716** | **3.3538** | **0.8590** | **Chấp nhận $H_0$** | Đúng |
| **`Cloud_Markov1_Stateless`** ($H_0$ đúng) | Lõi DR + Linear (WSL) | — | 2.5538 | 2.9234 | 0.4490 | Chấp nhận $H_0$ | Đúng |
| **`Cloud_Markov1_Stateless`** ($H_0$ đúng) | Lõi DR + MLP (WSL) | — | 2.4409 | 2.9534 | 0.7000 | Chấp nhận $H_0$ | Đúng |
| **`Cloud_NonMarkov_GCSpill`** ($H_0$ sai) | **TF 2.x MDN (TV2)** | `7 / 7` | **5.9009** | **3.3574** | **0.0000** | **Bác bỏ $H_0$** | Đúng |
| **`Cloud_NonMarkov_GCSpill`** ($H_0$ sai) | Lõi DR + Linear (WSL) | — | 5.9145 | 3.0472 | 0.0000 | Bác bỏ $H_0$ | Đúng |
| **`Cloud_NonMarkov_GCSpill`** ($H_0$ sai) | Lõi DR + MLP (WSL) | — | 5.8377 | 3.0508 | 0.0000 | Bác bỏ $H_0$ | Đúng |

*(Thời gian chạy full TF 2.x MDN trên Colab: `510.27s` cho `Cloud_Markov1_Stateless` và `517.52s` cho `Cloud_NonMarkov_GCSpill`.)*

---

## 2. Diễn giải ý nghĩa thống kê và vận hành hệ thống

### Kịch bản 1: `Cloud_Markov1_Stateless` — Cụm vận hành ổn định (Chấp nhận $H_0$)
- **Kết quả thống kê:** Với mạng MDN (`k_forward=3, k_backward=5`), thống kê kiểm định $\hat{S} = 2.6716$ nhỏ hơn ngưỡng tới hạn bootstrap $\hat{c}_{0.05} = 3.3538$, cho **$p$-value $= 0.8590 \gg 0.05$** (đồng thuận với kết quả chạy tại máy $0.449\text{--}0.700$). Kiểm tra phần dư sau bước trễ 1 ở Bước 1 cũng cho thấy tương quan với quá khứ $t-2$ đều rất nhỏ ($|r| \le 0.057, p \in [0.16, 0.73]$).
- **Ý nghĩa vận hành Cloud:** Khi cụm máy chủ xử lý tác vụ nhẹ, không tích tụ trạng thái dài hạn (stateless), **trạng thái tài nguyên cách đây 5 phút ($X_{t-1}$) đã chứa đủ thông tin** để dự báo phân phối tải hiện tại ($X_t$). Các thuật toán lọc trạng thái bậc 1 (như Bộ lọc Kalman ở phần của Nam) hoặc auto-scaling bậc 1 hoàn toàn hợp lệ và tiết kiệm chi phí tính toán.

### Kịch bản 2: `Cloud_NonMarkov_GCSpill` — Cụm Batch nặng có GC & Disk Spill trễ (Bác bỏ $H_0$)
- **Kết quả thống kê:** Dù Cross-validation đã tăng số thành phần hỗn hợp Gaussian lên mức cao nhất trong tập chọn (`k_forward=7, k_backward=7`) để mạng MDN học phân phối chuyển tiếp bậc 1 sát nhất có thể, thống kê kiểm định vẫn đạt **$\hat{S} = 5.9009$** (vượt xa ngưỡng $\hat{c}_{0.05} = 3.3574$), cho **$p$-value $= 0.0000 \ll 0.05$**. Nguyên nhân thể hiện rõ ở phần dư sau bước trễ 1: phần dư vẫn còn tương quan rất mạnh với $X_{t-2}$ ($|r| = 0.41\text{--}0.48, p < 10^{-24}$), đặc biệt phần dư `disk_io_wait(t)` tương quan dương mạnh với mức tràn `mem_heap_dev(t-2)` (`r = +0.4151, p = 2.65e-26`).
- **Ý nghĩa vận hành Cloud:** Khi cụm Spark/Kubernetes chạy batch nặng bị áp lực bộ nhớ (JVM Heap vượt ngưỡng ở $t-2$), quá trình dọn rác (GC) và xả dữ liệu xuống đĩa (Disk Spill) diễn ra trễ qua nhiều chu kỳ. Lúc này **tính chất Markov bậc 1 bị vi phạm** — nếu mô hình dự báo hay bộ lọc chỉ nhìn $X_{t-1}$, hệ thống sẽ dự đoán sai độ trễ I/O và mở rộng tài nguyên chậm nhịp; cần mở rộng cửa sổ trạng thái sang bậc $k \ge 2$ (tối thiểu 10 phút gần nhất).
