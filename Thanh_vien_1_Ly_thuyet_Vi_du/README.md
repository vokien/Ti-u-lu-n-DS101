# Thành viên 1: Lý thuyết tinh gọn & Ví dụ trực quan

## Phạm vi công việc

Theo phân công nhóm (xem `Thanh_vien_2_Phan_cong/THỐNG KÊ XÁC SUẤT CHUYÊN SÂU - TIỂU LUẬN.md`), bạn đảm nhận:

| Giai đoạn | Công việc |
|-----------|-----------|
| **1** | Tóm tắt ngắn gọn từ video: phân rã chuỗi Markov bậc 1 và ý tưởng filtering cơ bản |
| **2** | Làm 1 ví dụ tính tay/code nhỏ về rút gọn xác suất Markov bậc 1 và filtering (bảng số/biểu đồ đơn giản) |
| **3** | Viết phần diễn giải trực quan cơ chế dùng Generative Model để kiểm định giả thiết độc lập có điều kiện |
| **4** | Biên tập, rà soát tính mạch lạc giữa phần lý thuyết video và phần thực nghiệm paper; hoàn thiện định dạng tiểu luận |

## Tài liệu tham khảo cần đọc

1. **Video bài giảng:** https://www.youtube.com/watch?v=c2-QsPyT-FQ
2. **Paper gốc:** Zhou, Y., Shi, C., Li, L., & Yao, Q. (2023). *Testing for the Markov Property in Time Series via Deep Conditional Generative Learning*. JRSSB, 85(4), 1204-1222.
3. **Tài liệu hướng dẫn song ngữ (trong folder Thanh_vien_2_Phan_cong):**
   - `Noi_dung_trong_tam_Zhou_2023_Song_Ngu.md` - Chi tiết lý thuyết paper
   - `Huong_dan_Zhou_2023_va_Scope_Thanh_vien_2.md` - Phân tích scope và đối chiếu paper vs code

## Đầu vào từ Thành viên 2 (đã có sẵn trong `Thanh_vien_2_Phan_cong/`)

- **Kết quả 200 seeds mô phỏng:** Bảng so sánh `VAR(1)` (chấp nhận H₀, sai lầm loại I 4.5%) vs `VAR(2)` (bác bỏ H₀, lực kiểm định 100%)
- **Kết quả tái lập paper:** 
  - Temperature (7cityMonth.dat): p-value = 0.203 → Chấp nhận H₀ (khớp paper p = 0.110)
  - VAR(3) seed=0: p-value = 0.024 → Bác bỏ H₀
- **Trực giác minh họa (Hình 2):** So sánh phân phối sinh từ Xₜ₋₁ và phần dư theo Xₜ₋₂ cho VAR(1) vs VAR(2)

## Điểm bàn giao cần lưu ý

- Giai đoạn 2: Sử dụng ví dụ VAR(1) vs VAR(2) đã có sẵn trong báo cáo của Thành viên 2
- Giai đoạn 3: Tham khảo `Noi_dung_trong_tam_Zhou_2023_Song_Ngu.md` để viết phần diễn giải Generative Model
- Giai đoạn 4: Biên tập toàn bộ tiểu luận, đảm bảo mạch lạc Video → Paper → Thực nghiệm

## Cấu trúc thư mục đề xuất cho Thành viên 1

```
Thanh_vien_1_Ly_thuyet_Vi_du/
├── README.md                    # File này
├── Video_Summary.md            # Tóm tắt video: phân rã Markov bậc 1 & filtering
├── Visual_Examples/            # Ví dụ trực quan (code/notebook + hình ảnh)
│   ├── markov_decomposition.ipynb
│   └── filtering_example.ipynb
├── Generative_Model_Explainer.md  # Diễn giải cơ chế MDN tiến-lùi kiểm định độc lập có điều kiện
└── Thieu_Luan_Final/           # Bản hoàn chỉnh tiểu luận (Giai đoạn 4)
    ├── main.tex / main.md
    └── figures/
```

---

**Lưu ý:** Toàn bộ code, dữ liệu, kết quả thực nghiệm đã được Thành viên 2 chuẩn bị xong trong `Thanh_vien_2_Phan_cong/Thanh_vien_2_Thuc_nghiem/`. Bạn chỉ cần tập trung vào phần lý thuyết, ví dụ minh họa và biên tập văn bản.