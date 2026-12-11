# Phần Tiểu luận & Tài liệu Thuyết trình — Thành viên 3 (Khương)
## Ứng dụng Kiểm định Tính chất Markov bậc 1 trên Domain mới: Cloud / Big Data Telemetry

---

## 1. Vị trí của Phần 3 trong mạch nội dung chung (Nam → Kiên → Khương)

1. **Phần 1 (Nam — Lý thuyết & Filtering):** Giải thích vì sao Học máy xác suất cần tính chất Markov bậc 1 — giúp giảm độ phức tạp của mô hình chuỗi thời gian từ $O(N^2)$ bộ nhớ và $O(N^3)$ tính toán ở Gaussian Process xuống $O(1)$ thông qua hai bước **Predict – Update** (Bộ lọc Kalman).
2. **Phần 2 (Kiên — Tái lập Paper Zhou et al., 2023):** Trước khi giả định Markov bậc 1, cần công cụ kiểm định xem dữ liệu nhiều chiều có thật sự đạt bậc 1 không. Kiên đã tái lập thuật toán **Doubly Robust + Cross-fitting + MDN** trên TensorFlow 2.x (`Temperature: p = 0.203`, `VAR(3): p = 0.024`, 200 seeds: sai lầm loại I `4.5%`, lực kiểm định `100%`).
3. **Phần 3 (Khương — Domain mới & Đối chiếu):** Dùng lại nguyên pipeline của Kiên trên một lĩnh vực mới ngoài bài báo — **Giám sát hạ tầng Cloud / Big Data (Cloud Telemetry)** — để đánh giá khả năng tổng quát của phép kiểm định.

---

## 2. Thiết kế Dữ liệu & Tiền xử lý (Bước 1 & Bước 2)

- **Domain & Cấu trúc:** 4 chỉ số đo lường cụm Apache Spark / Kubernetes lấy mẫu mỗi 5 phút trong 50 giờ (`T = 600` mốc — chia hết cho $L = 3$ đoạn kiểm tra chéo, mỗi đoạn 200 mốc; `d = 4` chiều liên tục `float64`):
  - `cpu_util_dev` (Tải CPU), `mem_heap_dev` (Áp lực RAM/JVM Heap), `disk_io_wait` (Độ trễ I/O đĩa), `net_shuffle_dev` (Lưu lượng mạng shuffle).
- **Hai kịch bản đối chứng:**
  1. **`Cloud_Markov1_Stateless` ($H_0$ Đúng):** Cụm chạy tác vụ stateless ổn định, tuân theo Markov bậc 1 dừng chặt ($\rho = 0.7487 < 1$, cắt `burn_in = 500` bước đầu).
  2. **`Cloud_NonMarkov_GCSpill` ($H_0$ Sai — Có thành phần phi tuyến):** Cụm chạy batch nặng có phản hồi trễ bậc 2 ($\rho_{\text{lin}} = 0.7431 < 1$) kết hợp **hiệu ứng ngưỡng phi tuyến bị chặn** $\tanh(\max(0, \text{mem}_{t-2} - 0.45))$ mô phỏng việc tràn RAM ở $t-2$ kích hoạt Stop-the-World GC và Disk Spill trễ sang $t$ (tỷ lệ kích hoạt 22.7%).
- **Tiền xử lý đúng chuẩn đầu vào của bài báo:**
  - Dữ liệu sạch hoàn toàn: `0 NaN`, `0 Inf`, thời gian đơn điệu tăng, không trùng lặp.
  - **Đạt điều kiện chuỗi dừng (Assumption 1):** Toàn bộ 8/8 cột đều đạt kiểm định ADF với $p < 0.001$ (thống kê ADF từ `-10.26` đến `-27.24`, vượt xa ngưỡng tới hạn 1% là `-3.44`).
  - Chuẩn hóa Z-score (`mean = 0, std = 1`) từng cột, ép kiểu `np.float64`, và ổn định đều trên cả 3 đoạn (`mean ∈ [-0.11, +0.12]`, `std ∈ [0.90, 1.07]`).

---

## 3. Kết quả Kiểm định & Đối chiếu (Bước 3 & Bước 4)

Chạy trên **pipeline MDN TensorFlow 2.x của Thành viên 2** tại Google Colab với cấu hình chuẩn bài báo (`L=3, B=1000, M=100, Q=10, num_h=40, n_iter=6000, cv_numk=[1,3,5,7], bootstrap=1000, alpha=0.05`):

| Kịch bản | Chẩn đoán phần dư vs $t-2$ | $k_{\text{fwd}}/k_{\text{bwd}}$ | $\hat{S}$ / $\hat{c}_{0.05}$ (MDN TF2) | $p$-value (MDN TF2) | $p$-value đối chứng ở máy (Linear / MLP) | Kết luận ($\alpha=0.05$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **`Cloud_Markov1_Stateless`** | $|r| \le 0.057\ (p \ge 0.16)$ | `3 / 5` | `2.6716 / 3.3538` | **0.8590** | `0.4490 / 0.7000` | **Chấp nhận $H_0$** |
| **`Cloud_NonMarkov_GCSpill`** | $|r| = 0.41\text{--}0.48\ (p < 10^{-24})$ | `7 / 7` | `5.9009 / 3.3574` | **0.0000** | `0.0000 / 0.0000` | **Bác bỏ $H_0$** |

**Đối chiếu với bài báo gốc:**
- **`Cloud_Markov1_Stateless`** cho kết quả tương đồng với **Nhiệt độ 7 thành phố** (`p = 0.110` ở paper, `0.203` ở TV2) và **PM2.5 Bắc Kinh**: trạng thái hiện tại đủ tách quá khứ khỏi tương lai $\Rightarrow$ áp dụng Filtering / Auto-scaling bậc 1 là phù hợp.
- **`Cloud_NonMarkov_GCSpill`** tương đồng về bản chất với **Bệnh nhân Tiểu đường OhioT1DM** (bác bỏ bậc 1 vì thức ăn/insulin cần 4 giờ chuyển hóa): hiện tượng tích tụ RAM $\to$ GC/Disk Spill tạo độ trễ ẩn qua nhiều chu kỳ $\Rightarrow$ cần nâng bậc trạng thái lên $k \ge 2$ thay vì mặc định bậc 1.

---

## 4. Tóm tắt ý chính khi thuyết trình (khoảng 3 phút)

1. **Vai trò phần 3:** Nam nêu lý do cần Markov bậc 1, Kiên tái lập phép kiểm định của paper; phần 3 đưa đúng công cụ đó sang **domain Cloud / Big Data Telemetry** để kiểm chứng trên một lĩnh vực khác.
2. **Cách thiết kế dữ liệu (`T=600, d=4`):** Chọn 4 chỉ số liên tục (`CPU, RAM/Heap, Disk I/O, Network Shuffle`) và thêm **ngưỡng phi tuyến GC/Disk Spill ở $t-2$** — vừa đảm bảo tính dừng (ADF $p < 0.001$), vừa chứng minh kiểm định phát hiện được cả vi phạm phi tuyến.
3. **Kết quả chính:** Chạy bằng pipeline MDN TensorFlow 2.x của Kiên (`n_iter=6000`): cụm Stateless đạt $p = 0.859 > 0.05$ (chấp nhận Markov bậc 1); cụm Batch dính GC/Disk Spill cho $\hat{S} = 5.9009 > \hat{c}_{0.05} = 3.3574$, $p = 0.000$ (bác bỏ Markov bậc 1).
4. **Kết luận thực tiễn:** Trước khi dùng Kalman Filter hay Reinforcement Learning bậc 1 cho hệ thống thực tế, cần kiểm định tính chất Markov; nếu dữ liệu có cơ chế tích tụ/độ trễ ẩn thì phải tăng bậc mô hình lên $k \ge 2$.

### Một số câu hỏi vấn đáp thường gặp
- **Vì sao phải kiểm định ADF trước khi kiểm định Markov?**
  → Vì thuật toán chia chuỗi thành $L = 3$ đoạn nối tiếp (học ở đoạn đầu, kiểm tra ở đoạn sau); nếu chuỗi có xu hướng tăng/giảm (không dừng), mô hình sẽ dự đoán sai lệch do trượt miền giá trị và bác bỏ nhầm.
- **Vì sao chọn $T = 600$ và `float64`?**
  → $T = 600$ nằm trong khoảng độ dài của bài báo ($500\text{–}731$) và chia hết cho $L = 3$ (mỗi đoạn tròn 200 mẫu); `float64` khớp với chuẩn tính toán của `markov_test_kaggle.py`.
- **Bộ Cloud Telemetry này khác gì so với ví dụ `VAR(2)` của Thành viên 2?**
  → Ngoài tăng số chiều lên $d = 4$ có tương quan nhiễu chéo, kịch bản vi phạm có thêm thành phần ngưỡng phi tuyến ($\tanh(\max(0, \text{mem}_{t-2} - 0.45))$) mô phỏng Disk Spill khi tràn RAM.
