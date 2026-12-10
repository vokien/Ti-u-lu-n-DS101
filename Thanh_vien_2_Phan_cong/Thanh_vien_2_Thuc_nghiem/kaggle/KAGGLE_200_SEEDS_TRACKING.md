# Theo dõi 200 Seeds (Chặng 2) & Chặng 3 trên Kaggle (Phạm vi Thành viên 2)

- **Cập nhật lúc:** `2026-12-10 22:05 (UTC+7)`
- **Phạm vi sau rà soát:** Chỉ giữ lại phần việc thuộc Thành viên 2 (**Chặng 2:** `Stage2_VAR1_Markov`, `Stage2_VAR2_NonMarkov` đủ `200 / 200` seeds = `400` dòng; **Chặng 3:** `Stage3_Temp_7City`, `Stage3_VAR3_PaperSeed0`). Đã lược bỏ `Stage4_HCMC_Weather` (thuộc phần việc Thành viên 3).
- **File tổng hợp:**
  - [`data/results_200_seeds_merged.csv`](../data/results_200_seeds_merged.csv) (`400` dòng sạch, `0` NaN)
  - [`data/results_200_seeds_summary.json`](../data/results_200_seeds_summary.json)
  - [`data/results_stage3_summary.json`](../data/results_stage3_summary.json)
  - [`figures/fig6_kaggle_200_seeds_results.png`](../figures/fig6_kaggle_200_seeds_results.png)

## 1. Kết quả tổng hợp 200 / 200 Seeds (Chặng 2, `alpha = 0.05`)

| Thí nghiệm | Số seed | Tỷ lệ bác bỏ $H_0$ | Mean $\pm$ Std ($p$-value) | Median [IQR] ($p$-value) | Mean $\hat{S}$ / Mean $\hat{c}_{0{,}05}$ |
| :--- | ---: | :--- | :--- | :--- | :--- |
| `Stage2_VAR1_Markov` | 200 | **`0.0450`** (`9 / 200`) | `0.4979 ± 0.2667` | `0.4995` [`0.2785 - 0.7245`] | `2.2527` / `2.7036` |
| `Stage2_VAR2_NonMarkov` | 200 | **`1.0000`** (`200 / 200`) | `0.0000 ± 0.0000` | `0.0000` [`0.0000 - 0.0000`] | `6.4051` / `2.9045` |

## 2. Kết quả Chặng 3 (Cấu hình chuẩn tác giả, `test_lag = 1`)

| Kịch bản | `k_fwd / k_bwd` | $\hat{S}$ / $\hat{c}_{0{,}05}$ | $p$-value | Thời gian | Kết luận |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `Stage3_Temp_7City` | `7 / 7` | `3.4051` / `3.6793` | **`0.203`** | `740.17s` | Chấp nhận $H_0$ (khớp bài báo `p = 0.110`) |
| `Stage3_VAR3_PaperSeed0` | `3 / 3` | `3.3048` / `3.1613` | **`0.024`** | `275.00s` | Bác bỏ $H_0$ (đúng bậc 3) |
