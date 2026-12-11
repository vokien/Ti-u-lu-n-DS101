# Chọn Domain Dữ liệu mới — Thành viên 3 (Khương)

## 1. Domain lựa chọn: Cloud / Big Data Cluster Telemetry
- **Bối cảnh thực tế:** Theo dõi hiệu năng cụm máy chủ xử lý dữ liệu lớn (như Apache Spark / Kubernetes), lấy mẫu định kỳ mỗi **5 phút** trong **50 giờ liên tục** (`T = 600` mốc thời gian).
- **Lý do chọn domain này:**
  - Bài báo Zhou et al. (2023) đã kiểm định 3 lĩnh vực: **Khí tượng** (Nhiệt độ 7 thành phố), **Môi trường** (Bụi mịn PM2.5 Bắc Kinh), và **Y sinh** (Tiểu đường OhioT1DM).
  - Domain **Hạ tầng Cloud / Big Data** gắn trực tiếp với thực tế ngành Kỹ thuật Dữ liệu, nơi các hệ thống auto-scaling hoặc điều phối tài nguyên thường mặc định giả sử trạng thái cụm tuân theo tính chất Markov bậc 1.

## 2. Thiết kế 4 biến đo lường ($d = 4$, số thực liên tục `float64`)

| Chiều | Tên cột | Ý nghĩa kỹ thuật | Vai trò trong chuỗi thời gian |
| :---: | :--- | :--- | :--- |
| 1 | `cpu_util_dev` | Độ lệch mức tải CPU cụm (%) | Phản ứng nhanh với lượng tác vụ đến ở $t-1$ và tăng tải khi dọn rác bộ nhớ. |
| 2 | `mem_heap_dev` | Độ lệch áp lực RAM / JVM Heap (%) | Khi vượt ngưỡng ở $t-2$, hệ thống kích hoạt dọn rác (GC) và xả dữ liệu ra đĩa. |
| 3 | `disk_io_wait` | Độ lệch độ trễ chờ đọc/ghi đĩa (ms) | Tăng vọt phi tuyến sau 2 chu kỳ khi bộ nhớ tràn (Disk Spill). |
| 4 | `net_shuffle_dev` | Độ lệch lưu lượng mạng nội bộ (MB/s) | Kéo CPU và RAM tăng trong pha trao đổi dữ liệu (shuffle) và giảm khi nghẽn đĩa. |

## 3. Lý do xây dựng 2 kịch bản mô phỏng có kiểm soát

1. **Có đáp án đối chứng rõ ràng cho cả 2 chiều kiểm định ($H_0$ đúng và $H_0$ sai):**
   - **`cloud_markov1` ($H_0$ Đúng — Cụm chạy tác vụ nhẹ, stateless):** Mô hình VAR(1) 4 chiều dừng chặt ($\rho = 0.7487 < 1$) với ma trận hiệp phương sai nhiễu có tương quan chéo. Khi đã biết $t-1$, quá khứ $t-2$ không còn ảnh hưởng tới hiện tại.
   - **`cloud_non_markov` ($H_0$ Sai — Cụm chạy batch nặng bị GC & Disk Spill trễ):** Kết hợp phản hồi trễ bậc 2 ($\rho_{\text{lin}} = 0.7431 < 1$) **và thành phần ngưỡng phi tuyến bị chặn** $\tanh(\max(0, \text{mem}_{t-2} - 0.45))$ mô phỏng việc đầy RAM ở $t-2$ gây nghẽn đĩa trễ ở $t$ (kích hoạt ở 22.7% số mốc thời gian).
2. **Bổ sung yếu tố phi tuyến so với ví dụ `VAR(2)` của Thành viên 2:** Thành viên 2 đã kiểm chứng ví dụ tuyến tính `VAR(1)` vs `VAR(2)`, nên kịch bản vi phạm ở đây được bổ sung thêm hiệu ứng ngưỡng phi tuyến để kiểm tra sức mạnh của mạng nơ-ron MDN trong bài báo.
3. **Tương thích đúng định dạng pipeline của Thành viên 2 (`markov_test_kaggle.py`):**
   - `T = 600` chia hết cho `chunks = 3` (mỗi đoạn đúng 200 mốc, không bị lẻ mẫu).
   - `d = 4` thuần số thực liên tục, `dtype = float64`, không có NaN/Inf.
   - Bỏ `burn_in = 500` bước đầu và kiểm định ADF đạt tính dừng trên toàn bộ 8/8 cột ($p < 0.001$).

## 4. Tái lập dữ liệu
Do [.gitignore](../../.gitignore) bỏ qua `*.csv` và `*.npy`, dữ liệu được tái tạo lại giống hệt thông qua seed cố định (`SEED_M1 = 101`, `SEED_NM = 102`) bằng 2 script:
1. `Thanh_vien_3_Domain_moi/Data_Sourcing/generate_cloud_telemetry.py`
2. `Thanh_vien_3_Domain_moi/Data_Sourcing/preprocess_and_validate.py`
