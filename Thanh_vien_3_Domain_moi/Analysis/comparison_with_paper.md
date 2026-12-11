# Đối chiếu Kết quả Domain mới với Paper gốc Zhou et al. (2023)

## 1. Bảng so sánh tổng hợp (Kiểm định Markov bậc 1, $\alpha = 0.05$)

| Nguồn / Thành viên | Domain & Tập dữ liệu | Kích thước $(T, d)$ | $k_{\text{fwd}}/k_{\text{bwd}}$ | $\hat{S} / \hat{c}_{0.05}$ | $p$-value ($k=1$) | Kết luận | Giải thích cơ chế |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- | :--- |
| **Paper gốc (Mục 6)** | Khí tượng — Nhiệt độ 7 thành phố Đông TQ | $(528\text{–}540, 7)$ | — | — | `0.110` | Chấp nhận $H_0$ | Nhiệt độ tháng trước (sau khử mùa vụ) đủ dự báo phân phối tháng sau. |
| **Paper gốc (Mục 6)** | Môi trường — Bụi mịn PM2.5 Bắc Kinh | $(731, 74)$ | — | — | `> 0.05` | Chấp nhận $H_0$ | Mạng lưới 74 trạm đo nhiều chiều nhưng động học ngày vẫn gói gọn ở bậc 1. |
| **Paper gốc (Mục 6)** | Y sinh — Bệnh nhân Tiểu đường OhioT1DM | $(6 \times 1100, 4)$ | — | — | `< 0.001` | Bác bỏ $H_0$ | Thức ăn và insulin cần **4 giờ** chuyển hóa $\Rightarrow$ Markov bậc 4. |
| **TV2 (Kiên) tái lập** | Khí tượng — `7cityMonth.dat` (MDN TF2) | $(540, 7)$ | `7 / 7` | `3.4051 / 3.6793` | `0.203` | Chấp nhận $H_0$ | Tái lập thành công kết luận paper gốc bằng pipeline TF 2.x. |
| **TV2 (Kiên) tái lập** | Giả lập — Model 1 `VAR(3)` seed=0 (MDN TF2) | $(500, 3)$ | `3 / 3` | `3.3048 / 3.1613` | `0.024` | Bác bỏ $H_0$ | Phát hiện chính xác vi phạm Markov bậc 1 trên chuỗi có trễ bậc 3. |
| **TV2 (Kiên) 200 seeds** | Giả lập tuyến tính `VAR(1)` vs `VAR(2)` | $(600, 2)$ | — | — | Type I: `4.5%` / Power: `100%` | Kiểm soát chuẩn | Chứng minh sai lầm loại I đúng ngưỡng 5% và lực kiểm định 100%. |
| **TV3 (Khương) — Domain mới** | **Cloud Telemetry — Stateless (`cloud_markov1`, MDN TF2)** | $(600, 4)$ | `3 / 5` | `2.6716 / 3.3538` | **`0.859`** | **Chấp nhận $H_0$** | Tải stateless chỉ phụ thuộc 5 phút trước; tương tự kết quả bậc 1 ở Nhiệt độ & PM2.5. |
| **TV3 (Khương) — Domain mới** | **Cloud Telemetry — Batch + GC Spill (`cloud_non_markov`, MDN TF2)** | $(600, 4)$ | `7 / 7` | `5.9009 / 3.3574` | **`0.000`** | **Bác bỏ $H_0$** | Độ trễ tích tụ RAM $\to$ GC/Disk Spill (từ $t-2$) tương tự cơ chế "trễ chuyển hóa" ở bộ Tiểu đường OhioT1DM. |

---

## 2. Ba nhận xét rút ra khi đối chiếu

1. **Tính tổng quát của thuật toán Zhou et al. (2023):**
   Với cùng chuẩn đầu vào `(T, d)` `float64` đã đảm bảo tính dừng và chuẩn hóa, module `markov_test_kaggle.py` của Kiên chạy ổn định từ dữ liệu **Khí tượng**, **Môi trường**, **Y sinh** sang **Hạ tầng Cloud / Big Data** mà không cần sửa công thức kiểm định.
2. **Điểm tương đồng giữa Y sinh (OhioT1DM) và Hạ tầng Cloud (GC/Disk Spill):**
   Cả hai trường hợp bác bỏ $H_0$ đều có điểm chung là tồn tại **quá trình tích tụ có độ trễ** (chuyển hóa insulin trong cơ thể người vs. tích tụ rác bộ nhớ JVM Heap trước khi xả xuống đĩa). Ở bước thời gian ngắn (1 giờ ở Y sinh, 5 phút ở Cloud), mốc $X_{t-1}$ đơn lẻ chưa đủ để tách quá khứ khỏi tương lai.
3. **Ưu thế của mạng MDN trong việc kiểm soát sai số:**
   Ở `Cloud_NonMarkov_GCSpill`, dù Cross-validation đã chọn số cụm tối đa (`k_forward=7, k_backward=7`), kiểm định vẫn bác bỏ dứt khoát ($p = 0.000$); còn ở `Cloud_Markov1_Stateless`, mạng MDN (`k=3/5`) cho $p = 0.859$ ổn định hơn bộ sinh tuyến tính (`p = 0.449`), hạn chế báo động giả tốt hơn.
