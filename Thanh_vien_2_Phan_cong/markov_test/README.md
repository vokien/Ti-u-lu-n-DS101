# Kiểm định tính chất Markov trong chuỗi thời gian qua Học sinh có điều kiện sâu

Repository này chứa triển khai cho bài báo JRSSB *"Testing for the Markov Property in Time Series via Deep Conditional Generative Learning"* bằng Python.

## Tóm tắt bài báo

Tính chất Markov được áp dụng rộng rãi trong phân tích chuỗi thời gian. Do đó, kiểm định tính chất Markov, và liên quan đến đó là suy ra bậc của mô hình Markov, là việc cực kỳ quan trọng. Trong bài báo này, chúng tôi đề xuất một thủ tục kiểm định phi tham số cho tính chất Markov trong chuỗi thời gian đa chiều thông qua học sinh có điều kiện sâu. Chúng tôi cũng áp dụng kiểm định theo thứ tự để xác định bậc của mô hình Markov. Chúng tôi cho thấy kiểm định kiểm soát sai lầm loại I tiệm cận, và có lực kiểm định tiến gần 1. Đề xuất của chúng tôi đóng góp mới mẻ ở một số khía cạnh. Chúng tôi sử dụng và mở rộng học sinh trạng thái hiện tại để ước lượng các hàm mật độ có điều kiện, và thiết lập một cận trên sắc bén cho sai số xấp xỉ của các bộ ước lượng. Chúng tôi xây dựng một thống kê kiểm định song trùng bền vững, sử dụng ước lượng phi tham số nhưng đạt tốc độ hội tụ tham số. Chúng tôi cũng áp dụng chia mẫu và cross-fitting để tối thiểu hóa các điều kiện cần thiết để đảm bảo tính nhất quán của kiểm định. Chúng tôi chứng minh hiệu quả của kiểm định thông qua cả mô phỏng và ba ứng dụng dữ liệu thực tế.

## Hình ảnh minh họa

**Hình mô phỏng:**
<img align="center" src="fig_sim.png" alt="mô phỏng" width="600">

**Hình dữ liệu thực:**
<img align="center" src="fig_real.png" alt="dữ liệu thực" width="600">

## Yêu cầu môi trường

+ Python 3.6
    + numpy 1.18.5
    + scipy 1.5.4
    + torch 1.0.0
    + tensorflow 2.1.3
    + sklearn 0.23.2

## Tổng quan file

- `markov_test/`: Module này chứa tất cả các hàm Python dùng trong thực nghiệm số và phân tích dữ liệu thực.
  - `MDN_VAR_CV.py` chứa các hàm tiện ích để triển khai kiểm định MDN cho mô hình VAR.
  - `MDN_SHRED_CV.py` chứa các hàm tiện ích để triển khai kiểm định MDN cho mô hình Threshold.
  - `MDN_MARCH_CV.py` chứa các hàm tiện ích để triển khai kiểm định MDN cho mô hình MARCH.
  - `REAL.py` chứa các hàm tiện ích cho ứng dụng dữ liệu thực.
  - `_utility.py` và `_utility_RL.py` chứa các hàm cơ bản dùng trong mô phỏng và phân tích dữ liệu thực.
- `data/`: Thư mục chứa kết quả đầu ra và tập dữ liệu.
  - `7cityMonth.dat` là dữ liệu Temperature.
  - Dữ liệu PM2.5 có sẵn công khai tại [đây](https://archive.ics.uci.edu/ml/datasets/Beijing+PM2.5+Data).
  - Dữ liệu OhioT1DM có sẵn công khai tại [đây](http://smarthealth.cs.ohio.edu/OhioT1DM-dataset.html).
- `result/`: Thư mục chứa kết quả đầu ra.
  - `result.ipynb` là notebook Jupyter để xuất kết quả.
- `command.ls` chứa tất cả các lệnh Python để tái lập kết quả trong bài báo. Nó sẽ chạy tất cả các file `xxx_run_cv.py` trong thư mục chính. Bạn cũng có thể tùy chỉnh cấu hình siêu tham số theo ý muốn.