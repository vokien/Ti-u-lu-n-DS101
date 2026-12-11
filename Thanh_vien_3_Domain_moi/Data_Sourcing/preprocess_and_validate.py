"""Bước 2 (Thành viên 3): Tiền xử lý và kiểm tra dữ liệu chuẩn đầu vào cho code của Kiên.

Đọc 2 file CSV thô từ Bước 1 (`Data_Sourcing/raw_data/*.csv`), kiểm tra tính sạch
của chuỗi thời gian, chạy kiểm định tính dừng ADF (Augmented Dickey-Fuller) cho
từng cột, chuẩn hóa Z-score, kiểm tra độ ổn định trên 3 đoạn chia (L=3) và xuất
ra mảng NumPy `(600, 4)` kiểu `float64` dùng trực tiếp với `markov_test_kaggle.py`.

File xuất ra:
- `Processed_Data/cloud_markov1.npy` (kích thước (600, 4), float64)
- `Processed_Data/cloud_non_markov.npy` (kích thước (600, 4), float64)
- `Processed_Data/preprocessing_report.json`
- `Data_Sourcing/figures/fig3_preprocessed_distributions.png`
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# Định vị đường dẫn thư mục Thành viên 3 và module của Thành viên 2
DATA_SOURCING_DIR = os.path.dirname(os.path.abspath(__file__))
TV3_ROOT = os.path.dirname(DATA_SOURCING_DIR)
REPO_ROOT = os.path.dirname(TV3_ROOT)
RAW_DATA_DIR = os.path.join(DATA_SOURCING_DIR, "raw_data")
FIG_DIR = os.path.join(DATA_SOURCING_DIR, "figures")
PROCESSED_DIR = os.path.join(TV3_ROOT, "Processed_Data")
KAGGLE_DIR = os.path.join(
    REPO_ROOT,
    "Thanh_vien_2_Phan_cong",
    "Thanh_vien_2_Thuc_nghiem",
    "kaggle",
)

if KAGGLE_DIR not in sys.path:
    sys.path.insert(0, KAGGLE_DIR)

from markov_test_kaggle import build_lagged_basis  # noqa: E402

FEATURE_COLS = [
    "cpu_util_dev",
    "mem_heap_dev",
    "disk_io_wait",
    "net_shuffle_dev",
]


def adf_test_1d(x: np.ndarray, max_lag: int | None = None) -> dict[str, Any]:
    """Kiểm định tính dừng ADF (có hằng số) cho 1 cột dữ liệu.

    Ngưỡng tới hạn MacKinnon (2010) tại mức mẫu ~600 (regression='c'):
        1%: -3.441, 5%: -2.866, 10%: -2.569
    """
    try:
        from statsmodels.tsa.stattools import adfuller

        stat, p_val, used_lag, n_obs, crit, _ = adfuller(
            x, maxlag=max_lag, regression="c", autolag="AIC"
        )
        return {
            "method": "statsmodels.adfuller",
            "adf_stat": round(float(stat), 4),
            "p_value": float(p_val),
            "used_lag": int(used_lag),
            "n_obs": int(n_obs),
            "crit_1pct": round(float(crit["1%"]), 4),
            "crit_5pct": round(float(crit["5%"]), 4),
            "crit_10pct": round(float(crit["10%"]), 4),
            "is_stationary_5pct": bool(p_val < 0.05),
        }
    except ImportError:
        pass

    # Trường hợp môi trường chưa cài statsmodels: tính trực tiếp hồi quy OLS của kiểm định ADF và chọn trễ theo AIC
    y = np.asarray(x, dtype=np.float64)
    n = y.shape[0]
    dy = np.diff(y)
    if max_lag is None:
        max_lag = int(np.floor(12.0 * (n / 100.0) ** 0.25))

    best_aic = np.inf
    best_res: tuple[float, int, int] | None = None

    for lag in range(0, max_lag + 1):
        start = lag
        dep = dy[start:]
        n_eff = dep.shape[0]
        # Ma trận thiết kế gồm [hệ số chặn, y_{t-1}, các sai phân trễ dy_{t-1}..dy_{t-lag}]
        cols = [np.ones(n_eff, dtype=np.float64), y[start : n - 1]]
        for k in range(1, lag + 1):
            cols.append(dy[start - k : n - 1 - k])
        design = np.column_stack(cols)
        beta, _, _, _ = np.linalg.lstsq(design, dep, rcond=None)
        resid = dep - design @ beta
        rss = float(np.sum(resid ** 2))
        sigma2 = rss / (n_eff - design.shape[1])
        cov_beta = sigma2 * np.linalg.inv(design.T @ design)
        se_gamma = float(np.sqrt(cov_beta[1, 1]))
        t_stat = float(beta[1] / se_gamma)
        aic = n_eff * np.log(rss / n_eff) + 2.0 * design.shape[1]
        if aic < best_aic:
            best_aic = aic
            best_res = (t_stat, lag, n_eff)

    assert best_res is not None
    t_stat, used_lag, n_eff = best_res
    crit_1, crit_5, crit_10 = -3.4413, -2.8664, -2.5693
    is_stat = bool(t_stat < crit_5)
    approx_p_note = "< 0.001" if t_stat < -4.0 else ("< 0.01" if t_stat < crit_1 else ("< 0.05" if is_stat else ">= 0.05"))
    return {
        "method": "exact_ols_adf_mackinnon",
        "adf_stat": round(t_stat, 4),
        "p_value_bound": approx_p_note,
        "used_lag": int(used_lag),
        "n_obs": int(n_eff),
        "crit_1pct": crit_1,
        "crit_5pct": crit_5,
        "crit_10pct": crit_10,
        "is_stationary_5pct": is_stat,
    }


def preprocess_single_dataset(csv_path: str, out_npy_path: str, name: str) -> dict[str, Any]:
    """Đọc CSV thô, kiểm tra timestamp, kiểm định dừng ADF, chuẩn hóa Z-score và lưu .npy."""
    df = pd.read_csv(csv_path, parse_dates=["timestamp"])
    if not df["timestamp"].is_monotonic_increasing:
        raise AssertionError(f"{name}: mốc thời gian không tăng dần.")
    if df["timestamp"].duplicated().any():
        raise AssertionError(f"{name}: bị trùng mốc thời gian.")

    df = df.set_index("timestamp").sort_index()
    missing_cols = [c for c in FEATURE_COLS if c not in df.columns]
    if missing_cols:
        raise AssertionError(f"{name}: thiếu cột đặc trưng {missing_cols}")

    raw_df = df[FEATURE_COLS].copy()
    raw_nan = int(raw_df.isna().sum().sum())
    if raw_nan > 0:
        raw_df = raw_df.interpolate(method="time").dropna()

    raw_arr = raw_df.to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(raw_arr)):
        raise AssertionError(f"{name}: còn giá trị NaN hoặc Inf sau khi làm sạch.")

    # Kiểm định tính dừng ADF cho từng biến
    adf_results = {}
    for j, col in enumerate(FEATURE_COLS):
        res = adf_test_1d(raw_arr[:, j])
        adf_results[col] = res
        if not res["is_stationary_5pct"]:
            raise AssertionError(
                f"{name}: cột '{col}' không đạt tính dừng ADF (stat={res['adf_stat']})."
            )

    # Chuẩn hóa Z-score (trung bình = 0, độ lệch chuẩn = 1) và giữ kiểu float64
    scaler = StandardScaler()
    scaled_arr = scaler.fit_transform(raw_arr).astype(np.float64)

    # Kiểm tra đúng yêu cầu đầu vào của module markov_test_kaggle.py
    n_obs, x_dims = scaled_arr.shape
    if scaled_arr.ndim != 2 or n_obs < 300 or x_dims < 2:
        raise AssertionError(f"{name}: kích thước không hợp lệ {scaled_arr.shape}")
    if n_obs % 3 != 0:
        raise AssertionError(f"{name}: T={n_obs} không chia hết cho 3 đoạn")
    if scaled_arr.dtype != np.float64:
        raise AssertionError(f"{name}: bắt buộc kiểu float64, đang là {scaled_arr.dtype}")
    if not np.all(np.isfinite(scaled_arr)):
        raise AssertionError(f"{name}: có NaN/Inf sau khi chuẩn hóa")

    # Thử gọi hàm build_lagged_basis của Thành viên 2 để chắc chắn tương thích
    z_basis = build_lagged_basis(scaled_arr, test_lag=1)
    if z_basis.shape != (n_obs, x_dims) or z_basis.dtype != np.float64:
        raise AssertionError(f"{name}: không khớp build_lagged_basis: {z_basis.shape}")

    # Kiểm tra độ ổn định giữa 3 đoạn (mỗi đoạn 200 mẫu) phục vụ cross-fitting
    chunk_len = n_obs // 3
    chunk_stats = []
    for c in range(3):
        sub = scaled_arr[c * chunk_len : (c + 1) * chunk_len]
        chunk_stats.append(
            {
                "chunk": c + 1,
                "range": [c * chunk_len, (c + 1) * chunk_len],
                "mean": [round(float(v), 4) for v in np.mean(sub, axis=0)],
                "std": [round(float(v), 4) for v in np.std(sub, axis=0)],
            }
        )

    np.save(out_npy_path, scaled_arr)
    reloaded = np.load(out_npy_path)
    if not np.array_equal(scaled_arr, reloaded):
        raise AssertionError(f"{name}: đọc lại file .npy không khớp dữ liệu đã lưu!")

    return {
        "name": name,
        "source_csv": os.path.relpath(csv_path, TV3_ROOT),
        "output_npy": os.path.relpath(out_npy_path, TV3_ROOT),
        "shape": [int(n_obs), int(x_dims)],
        "dtype": str(reloaded.dtype),
        "file_size_kb": round(os.path.getsize(out_npy_path) / 1024.0, 2),
        "raw_nan_count": raw_nan,
        "processed_nan_count": int(np.isnan(reloaded).sum()),
        "processed_inf_count": int(np.isinf(reloaded).sum()),
        "scaler_mean_raw": [round(float(v), 4) for v in scaler.mean_],
        "scaler_std_raw": [round(float(v), 4) for v in scaler.scale_],
        "processed_mean": [round(float(v), 6) for v in np.mean(reloaded, axis=0)],
        "processed_std": [round(float(v), 6) for v in np.std(reloaded, axis=0)],
        "adf_stationarity": adf_results,
        "chunk_stability_L3": chunk_stats,
        "tv2_pipeline_compatible": True,
    }


def plot_preprocessed_distributions(arr_m1: np.ndarray, arr_nm: np.ndarray) -> None:
    """Vẽ biểu đồ phân phối 4 cột sau chuẩn hóa Z-score."""
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.5), sharex=True)
    for j, col in enumerate(FEATURE_COLS):
        axes[0, j].hist(arr_m1[:, j], bins=28, color="#2ca02c", alpha=0.75, edgecolor="white")
        axes[0, j].set_title(f"Markov-1: {col}", fontsize=9)
        axes[0, j].grid(alpha=0.25)

        axes[1, j].hist(arr_nm[:, j], bins=28, color="#d62728", alpha=0.75, edgecolor="white")
        axes[1, j].set_title(f"Non-Markov: {col}", fontsize=9)
        axes[1, j].set_xlabel("Z-score")
        axes[1, j].grid(alpha=0.25)

    axes[0, 0].set_ylabel("Tần suất (H0 Đúng)")
    axes[1, 0].set_ylabel("Tần suất (H0 Sai)")
    fig.suptitle(
        "Phân phối 4 chỉ số Cloud Telemetry sau chuẩn hóa Z-score (float64, T=600, d=4)",
        fontsize=11,
    )
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig3_preprocessed_distributions.png"), dpi=200)
    plt.close(fig)


def main() -> None:
    """Chạy Bước 2: Tiền xử lý và xuất file .npy cho cả 2 tập dữ liệu."""
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    rep_m1 = preprocess_single_dataset(
        os.path.join(RAW_DATA_DIR, "cloud_markov1_raw.csv"),
        os.path.join(PROCESSED_DIR, "cloud_markov1.npy"),
        "cloud_markov1",
    )
    rep_nm = preprocess_single_dataset(
        os.path.join(RAW_DATA_DIR, "cloud_non_markov_raw.csv"),
        os.path.join(PROCESSED_DIR, "cloud_non_markov.npy"),
        "cloud_non_markov",
    )

    arr_m1 = np.load(os.path.join(PROCESSED_DIR, "cloud_markov1.npy"))
    arr_nm = np.load(os.path.join(PROCESSED_DIR, "cloud_non_markov.npy"))
    plot_preprocessed_distributions(arr_m1, arr_nm)

    report = {
        "schema_target": "Thanh_vien_2_Phan_cong/Thanh_vien_2_Thuc_nghiem/kaggle/markov_test_kaggle.py",
        "required_contract": {
            "type": "numpy.ndarray (2D)",
            "shape": [600, 4],
            "dtype": "float64",
            "chunks_divisible_by_3": True,
            "zero_nan_inf": True,
            "stationary_adf_5pct": True,
            "zscore_standardized": True,
        },
        "datasets": {
            "cloud_markov1": rep_m1,
            "cloud_non_markov": rep_nm,
        },
    }
    report_path = os.path.join(PROCESSED_DIR, "preprocessing_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("=== HOÀN TẤT BƯỚC 2: TIỀN XỬ LÝ & KIỂM ĐỊNH DỪNG ===")
    for name, rep in [("cloud_markov1", rep_m1), ("cloud_non_markov", rep_nm)]:
        adf_stats = {c: rep["adf_stationarity"][c]["adf_stat"] for c in FEATURE_COLS}
        print(
            f"[ĐẠT] {name}: shape={rep['shape']}, dtype={rep['dtype']}, "
            f"dung lượng={rep['file_size_kb']} KB, ADF={adf_stats}"
        )
    print(f"Đã lưu báo cáo tại: {report_path}")


if __name__ == "__main__":
    main()
