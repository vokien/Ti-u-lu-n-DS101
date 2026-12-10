# Hướng dẫn chạy Suite Kiểm định MDN trên Kaggle (Khi Kaggle sẵn sàng)

Thư mục này đã đóng gói sẵn mã nguồn tương thích **TensorFlow 2.x** (không phụ thuộc `tensorflow_probability` hay Keras phiên bản cũ) và dùng `@tf.function` để tăng tốc chạy đồ thị trên Kaggle.

---

## 1. Thành phần đi kèm

- [`markov_test_kaggle.py`](./markov_test_kaggle.py): Mô-đun cài đặt lại `REAL.py` + `MDN_VAR_CV.py` + `S_hat`, `Sigma_q`, `bootstrap_p_value` từ `_core_test_fun.py`.
- [`run_all_stages_kaggle.py`](./run_all_stages_kaggle.py): Script chạy tuần tự 4 thí nghiệm (`test_lag = 1`) cho Chặng 2 và Chặng 3, xuất bảng `results_summary.csv`, `results_summary.json`, biểu đồ `fig_kaggle_pvalues.png` và đóng gói tất cả thành `results_tv2.zip`.
- [`kaggle_markov_test_tv2.ipynb`](./kaggle_markov_test_tv2.ipynb): Notebook Kaggle chạy độc lập (đã nhúng sẵn mã nguồn từ `markov_test_kaggle.py` và `run_all_stages_kaggle.py`), chỉ cần gắn dataset chứa 4 file `.npy` trong `/kaggle/input/`.

---

## 2. Các bước chạy trên Kaggle

1. **Upload Dataset lên Kaggle:**
   - Upload thư mục `data/` (chứa 4 file `.npy` như `stage3_temp_7city_deseasonalized.npy`, ...). *Không cần upload các file `.py` vào dataset khi chạy qua notebook.*
2. **Mở Notebook trên Kaggle:**
   - Import [`kaggle_markov_test_tv2.ipynb`](./kaggle_markov_test_tv2.ipynb) vào Kaggle Notebook và gắn Dataset vừa tạo ở mục *Add Input*.
   - **Chọn Accelerator:** Bật GPU T4 hoặc chạy CPU Kaggle (với `@tf.function` và mạng 1 lớp ẩn 20-40 nút, dữ liệu nhỏ `T=500..731`, chế độ CPU/GPU đều chạy ổn; giữ `Save & Run All (Commit)` tuần tự từng kernel GPU nếu bật GPU).
3. **Kiểm tra nhanh trước (tùy chọn) rồi chạy chuẩn:**
   - Muốn kiểm thử luồng trong ~1-2 phút: đặt `FAST_CHECK = True` (`B=100, M=20, n_iter=200, cv_numk=[1, 3]`).
   - Để lấy số liệu chính thức cho tiểu luận: giữ `FAST_CHECK = False` (`B=1000, M=100, Q=10, L=3, lr=0.005, n_iter=6000, cv_numk=[1, 3, 5, 7]`).
4. **Tải kết quả về bằng 1 click:**
   - Sau khi kernel chạy xong (`COMPLETE`), vào tab **Output** của Kaggle và tải file **`results_tv2.zip`** (hoặc `results_summary.csv` + `fig_kaggle_pvalues.png`).

---

## 3. Chạy bằng dòng lệnh (nếu dùng Kaggle CLI hoặc máy có TensorFlow)

```bash
# Kiểm thử nhanh
python run_all_stages_kaggle.py --data-dir ../data --output-dir ./out_fast --fast-check

# Chạy chuẩn cấu hình bài báo
python run_all_stages_kaggle.py --data-dir ../data --output-dir ./out_full
```
