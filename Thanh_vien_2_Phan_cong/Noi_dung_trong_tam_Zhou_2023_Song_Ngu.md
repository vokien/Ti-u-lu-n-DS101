# Trọng tâm Bài báo Zhou et al. (2023) — Phạm vi Thành viên 2 (Chốt Scope & Repro Code Paper gốc)

> **Tài liệu gốc:** Yunzhe Zhou, Chengchun Shi, Lexin Li, and Qiwei Yao (2023). *"Testing for the Markov property in time series via deep conditional generative learning"*, JRSSB, Vol. 85, No. 4, pp. 1204-1222.  
> **Mã nguồn cục bộ:** [`markov_test/`](./markov_test/)  
> **Scope chốt cho Thành viên 2 (Giai đoạn 1 - 4):** Tập trung vào **ý tưởng kiểm định tính chất Markov bậc 1 bằng mô hình sinh**, chọn **1 kịch bản test bậc 1 gọn nhẹ nhất** (`REAL.py` trên `data/7cityMonth.dat`) và chuẩn hóa pipeline đầu vào `(T, d)` để **Người 3** tái sử dụng cho domain mới; **bỏ qua toàn bộ định lý, chứng minh hội tụ và thuật toán chọn bậc phức tạp ($k > 1$)**.

---

## 1. Ý tưởng chung & Bối cảnh bài toán (Abstract & Section 1)

- **Câu hỏi trung tâm:** Tính chất Markov giúp đơn giản hóa suy luận chuỗi thời gian trong Học máy xác suất (rút gọn chuỗi dài thành tích các bước chuyển tiếp ngắn để bài toán tính toán được). Tuy nhiên trên dữ liệu thực tế nhiều chiều, làm sao kiểm chứng được giả thiết Markov bậc 1 có thực sự tồn tại hay không?
- **Vấn đề của phương pháp cổ điển (Lời nguyền chiều):** Các phép kiểm định phi tham số truyền thống (như *kernel smoothers*, *LPRs*) suy giảm độ chính xác nghiêm trọng khi số chiều $d$ tăng cao (dữ liệu thưa thớt), dẫn đến **phóng đại sai lầm loại I** (bác bỏ nhầm chuỗi Markov) hoặc **lực kiểm định thấp** (bỏ sót chuỗi không phải Markov).
- **Hướng giải quyết của bài báo:** Thay vì ước lượng mật độ cổ điển, dùng **mô hình sinh có điều kiện sâu (MDN)** để học phân phối chuyển tiếp từ hiện tại $X_t$, sinh dữ liệu giả lập rồi đối chiếu với dữ liệu thực tế.

---

## 2. Phát biểu bài toán kiểm định bậc 1 (Section 2.1)

Đặt câu hỏi trực quan: *"Liệu tương lai $X_{t+1}$ có thực sự độc lập với quá khứ $X_{t-1}$ (lịch sử trước $X_t$) khi đã biết hiện tại $X_t$ hay không?"*

- **$H_0$ (Giả thuyết không):** Chuỗi thời gian thỏa mãn tính chất Markov bậc 1 ($X_{t+1}$ chỉ phụ thuộc vào $X_t$, độc lập với quá khứ xa hơn).
- **$H_A$ (Giả thuyết đối):** Chuỗi thời gian vi phạm tính chất Markov bậc 1.

---

## 3. Ý tưởng mô hình sinh & Song trùng bền vững (Section 2.2 & 3.1 — Đọc lướt)

- **Mô hình sinh MDN (*Mixture Density Network*):** Kết hợp mạng nơ-ron sâu (DNN) và mô hình hỗn hợp Gaussian (GMM) để học phân phối có điều kiện nhiều chiều (bằng cách tách thành từng chiều $1 \dots d$ theo thứ tự).
- **Cơ chế kết hợp tiến - lùi (*Doubly Robust*):** Thay vì chỉ dùng 1 mô hình sinh tiến ($X_t \mid X_{t-1}$), tác giả dùng thêm mô hình sinh lùi ($X_{t-1} \mid X_t$) để triệt tiêu sai số thiên vị khi so sánh phân phối giả lập với phân phối thực tế.

---

## 4. Luồng Input / Output & 5 bước thực thi cốt lõi (Section 3.2 & Algorithm 1)

Để đọc hiểu phần nhỏ nhất, gọn nhất của code gốc cho **Markov bậc 1 (`test_lag = 1`)**:

- **Input:**
  - Chuỗi thời gian đa chiều $\{X_t\}_{t=1,\dots,T}$ dạng mảng 2D `(T, d)`.
  - Các siêu tham số chính: số đoạn chia mẫu $L = 3$, số mẫu giả lập $M = 100$, số cặp chiếu ngẫu nhiên $B = 1000$, độ trễ kiểm định tối đa $Q = 10$, số thành phần hỗn hợp $G$ (chọn tự động qua Cross-Validation).
- **Quy trình xử lý (5 bước):**
  1. Chia chuỗi thành $L$ đoạn không giao nhau (*cross-fitting*): dùng các đoạn đầu để huấn luyện, giữ đoạn kế tiếp để kiểm tra nhằm tránh overfitting.
  2. Huấn luyện 2 mạng MDN (tiến & lùi) và sinh $M$ mẫu giả lập tại mỗi điểm điều kiện.
  3. So sánh phân phối giả lập với dữ liệu thực tế để tính thống kê sai lệch $\hat{S}$.
  4. Dùng *Bootstrap* để tính ngưỡng tới hạn $\hat{c}_\alpha$ (hoặc $p$-value).
  5. **Kết luận:** Nếu dữ liệu giả lập giống phân phối thực tế ($p\text{-value} > \alpha$, thường $\alpha = 0{,}05$) $\implies$ chấp nhận $H_0$ (**thỏa mãn Markov bậc 1**); ngược lại bác bỏ $H_0$.
- **Output thực tế trong code:** Hàm `real()` trả về giá trị **$p$-value**.

---

## 5. Ví dụ kết quả chuẩn của bài báo ở bậc 1 (Section 6, Table 2)

| Bộ dữ liệu | Số chiều ($d$) | Độ dài ($T$) | $p$-value ($k=1$) | Kết luận ($\alpha = 0{,}05$) |
| :--- | ---: | ---: | ---: | :--- |
| **Temperature** *(kịch bản mẫu được chốt)* — 7 thành phố Đông Trung Quốc (`data/7cityMonth.dat`: 540×7) | 7 | 528 | `0.110` | Chấp nhận $H_0$ (thỏa mãn Markov bậc 1) |
| **PM2.5** — 74 trạm Bắc Kinh *(tham chiếu thêm)* | 74 | 731 | `0.394` | Chấp nhận $H_0$ (thỏa mãn Markov bậc 1) |

*(Lưu ý thực hành từ Section 5: 1 lần lặp chạy trên laptop 1 CPU mất ~20 phút, nên khi chạy thử nghiệm ở Giai đoạn 3 hoặc khi Người 3 chạy trên domain mới nên ưu tiên đẩy lên Kaggle.)*
