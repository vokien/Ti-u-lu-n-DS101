"""Bước 1 (Thành viên 3): Sinh 2 bộ dữ liệu chuỗi thời gian Cloud / Big Data Telemetry.

Tạo 2 chuỗi thời gian 4 chiều sạch và đảm bảo tính dừng (T = 600 mốc, mỗi mốc
cách nhau 5 phút tương ứng 50 giờ vận hành cụm máy chủ, d = 4 chỉ số):

1. `cloud_markov1` (Giả thuyết H0 đúng - Cụm xử lý tác vụ nhẹ stateless):
   Chuỗi VAR(1) chuẩn Markov bậc 1, có ma trận hiệp phương sai nhiễu tương quan
   chéo giữa các chỉ số và bán kính phổ rho(A1) < 1.

2. `cloud_non_markov` (Giả thuyết H0 sai - Cụm chạy batch nặng bị GC / Disk Spill):
   Bổ sung yếu tố phi tuyến so với mô hình tuyến tính VAR(2) của Thành viên 2:
   - Phản hồi trễ tuyến tính từ t-2 (bán kính phổ ma trận đồng hành < 1), kèm
   - Hiệu ứng ngưỡng phi tuyến bị chặn `tanh(max(0, mem_heap[t-2] - tau))`
     mô phỏng hiện tượng đầy RAM/JVM Heap ở t-2 làm kích hoạt dọn rác (GC) và
     xả dữ liệu xuống ổ cứng (Disk Spill) trễ sang mốc t.

File xuất ra trong `Thanh_vien_3_Domain_moi/Data_Sourcing/`:
- `raw_data/cloud_markov1_raw.csv`
- `raw_data/cloud_non_markov_raw.csv`
- `generation_diagnostics.json`
- `figures/fig1_cloud_trajectories.png`
- `figures/fig2_cloud_residual_lag2_diagnostics.png`
"""

from __future__ import annotations

import json
import os
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


# Đường dẫn thư mục làm việc của Thành viên 3
DATA_SOURCING_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_DIR = os.path.join(DATA_SOURCING_DIR, "raw_data")
FIG_DIR = os.path.join(DATA_SOURCING_DIR, "figures")

COLUMNS = [
    "cpu_util_dev",     # Chiều 0: Độ lệch mức tải CPU cụm (%)
    "mem_heap_dev",     # Chiều 1: Độ lệch áp lực RAM / JVM Heap (%)
    "disk_io_wait",     # Chiều 2: Độ lệch độ trễ đọc/ghi đĩa (ms)
    "net_shuffle_dev",  # Chiều 3: Độ lệch lưu lượng mạng nội bộ (MB/s)
]

T_OBS = 600       # Chọn 600 để chia hết cho 3 đoạn (mỗi đoạn 200 mốc)
BURN_IN = 500     # Bỏ 500 bước đầu để chuỗi ổn định vào trạng thái dừng
SEED_M1 = 101     # Seed cố định để chạy lại ra đúng dữ liệu giống nhau
SEED_NM = 102


def companion_spectral_radius(mats: list[np.ndarray]) -> float:
    """Tính bán kính phổ của ma trận đồng hành để kiểm tra điều kiện chuỗi dừng (< 1)."""
    p = len(mats)
    d = mats[0].shape[0]
    top = np.concatenate(mats, axis=1)
    if p == 1:
        comp = top
    else:
        eye_block = np.eye(d * (p - 1), dtype=np.float64)
        zero_block = np.zeros((d * (p - 1), d), dtype=np.float64)
        bottom = np.concatenate([eye_block, zero_block], axis=1)
        comp = np.concatenate([top, bottom], axis=0)
    eigvals = np.linalg.eigvals(comp)
    return float(np.max(np.abs(eigvals)))


def build_noise_covariance() -> np.ndarray:
    """Tạo ma trận hiệp phương sai nhiễu xác định dương cho 4 chỉ số hệ thống."""
    corr = np.array(
        [
            [1.00, 0.30, 0.15, 0.35],
            [0.30, 1.00, 0.25, 0.20],
            [0.15, 0.25, 1.00, 0.10],
            [0.35, 0.20, 0.10, 1.00],
        ],
        dtype=np.float64,
    )
    sigma_scale = 0.25
    cov = sigma_scale * corr
    eigvals = np.linalg.eigvalsh(cov)
    if np.min(eigvals) <= 0.0:
        raise ValueError("Ma trận hiệp phương sai nhiễu phải xác định dương.")
    return cov


def generate_cloud_markov1(
    n_obs: int = T_OBS,
    burn_in: int = BURN_IN,
    seed: int = SEED_M1,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Sinh kịch bản 1: Chuỗi Cloud Telemetry dừng, chuẩn Markov bậc 1."""
    # Ma trận hệ số tác động từ t-1 sang t
    a1 = np.array(
        [
            [0.50, 0.12, -0.05, 0.15],
            [0.14, 0.55, 0.04, 0.10],
            [0.05, 0.16, 0.42, 0.08],
            [0.12, 0.06, 0.04, 0.48],
        ],
        dtype=np.float64,
    )
    rho = companion_spectral_radius([a1])
    if rho >= 0.95:
        raise ValueError(f"Bán kính phổ của A1 quá gần 1: {rho:.4f}")

    cov = build_noise_covariance()
    d = a1.shape[0]
    total_len = n_obs + burn_in
    rng = np.random.default_rng(seed)

    series = np.zeros((total_len, d), dtype=np.float64)
    eps = rng.multivariate_normal(np.zeros(d), cov, size=total_len)
    series[0] = eps[0]

    for t in range(1, total_len):
        series[t] = a1 @ series[t - 1] + eps[t]

    out = series[burn_in:].copy()
    meta = {
        "scenario": "cloud_markov1",
        "ground_truth_markov_order": 1,
        "expected_h0_decision": "Accept H0 (p > 0.05)",
        "n_obs": n_obs,
        "x_dims": d,
        "burn_in": burn_in,
        "seed": seed,
        "spectral_radius_linear": round(rho, 6),
        "nonlinear_threshold_enabled": False,
    }
    return out, meta


def generate_cloud_non_markov(
    n_obs: int = T_OBS,
    burn_in: int = BURN_IN,
    seed: int = SEED_NM,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Sinh kịch bản 2: Vi phạm Markov bậc 1 (trễ tuyến tính t-2 + ngưỡng GC/Disk Spill)."""
    # Tác động tức thời từ mốc t-1
    a1 = np.array(
        [
            [0.32, 0.08, -0.04, 0.10],
            [0.10, 0.35, 0.04, 0.08],
            [0.04, 0.12, 0.28, 0.06],
            [0.08, 0.05, 0.03, 0.30],
        ],
        dtype=np.float64,
    )
    # Tác động phản hồi trễ từ mốc t-2 khi hàng đợi xử lý bị dồn
    a2 = np.array(
        [
            [-0.42, 0.22, -0.05, 0.08],
            [-0.08, -0.45, 0.12, -0.05],
            [0.05, 0.32, -0.38, 0.04],
            [-0.10, -0.18, 0.06, -0.40],
        ],
        dtype=np.float64,
    )
    rho = companion_spectral_radius([a1, a2])
    if rho >= 0.90:
        raise ValueError(f"Bán kính phổ tuyến tính quá cao: {rho:.4f}")

    # Ngưỡng tràn RAM ở t-2 kích hoạt dọn rác GC và nghẽn ổ cứng phi tuyến sang t
    gc_threshold = 0.45
    gc_weights = np.array([0.55, -0.25, 0.95, -0.40], dtype=np.float64)

    cov = build_noise_covariance()
    d = a1.shape[0]
    total_len = n_obs + burn_in
    rng = np.random.default_rng(seed)

    series = np.zeros((total_len, d), dtype=np.float64)
    eps = rng.multivariate_normal(np.zeros(d), cov, size=total_len)
    series[:2] = eps[:2]

    trigger_count = 0
    for t in range(2, total_len):
        mem_lag2 = series[t - 2, 1]
        spill_activation = float(np.tanh(max(0.0, mem_lag2 - gc_threshold)))
        if t >= burn_in and spill_activation > 0.0:
            trigger_count += 1
        series[t] = (
            a1 @ series[t - 1]
            + a2 @ series[t - 2]
            + gc_weights * spill_activation
            + eps[t]
        )

    out = series[burn_in:].copy()
    meta = {
        "scenario": "cloud_non_markov",
        "ground_truth_markov_order": 2,
        "expected_h0_decision": "Reject H0 (p <= 0.05)",
        "n_obs": n_obs,
        "x_dims": d,
        "burn_in": burn_in,
        "seed": seed,
        "spectral_radius_linear": round(rho, 6),
        "nonlinear_threshold_enabled": True,
        "gc_threshold_tau": gc_threshold,
        "gc_trigger_rate": round(trigger_count / n_obs, 4),
        "gc_weights": gc_weights.tolist(),
    }
    return out, meta


def diagnose_series(series: np.ndarray, name: str) -> dict[str, Any]:
    """Kiểm tra chất lượng dữ liệu và đo tương quan giữa phần dư bậc 1 với quá khứ t-2."""
    if series.ndim != 2 or series.shape != (T_OBS, len(COLUMNS)):
        raise AssertionError(f"{name}: sai kích thước {series.shape}")
    if series.dtype != np.float64:
        raise AssertionError(f"{name}: cần float64, nhận được {series.dtype}")
    if not np.all(np.isfinite(series)):
        raise AssertionError(f"{name}: dữ liệu có chứa NaN hoặc Inf!")

    stds = np.std(series, axis=0)
    if np.any(stds < 1e-6):
        raise AssertionError(f"{name}: có cột bị hằng số: {stds}")

    # Hồi quy 1 bước X_t theo X_{t-1} rồi kiểm tra phần dư còn dính dáng gì tới X_{t-2} không
    x_prev2 = series[:-2, :]
    x_prev1 = series[1:-1, :]
    x_curr = series[2:, :]
    design = np.column_stack([np.ones(x_prev1.shape[0]), x_prev1])
    beta, _, _, _ = np.linalg.lstsq(design, x_curr, rcond=None)
    pred = design @ beta
    resid = x_curr - pred

    lag2_corrs = []
    for j, col in enumerate(COLUMNS):
        r_val, p_val = stats.pearsonr(resid[:, j], x_prev2[:, j])
        lag2_corrs.append(
            {
                "column": col,
                "r_resid_vs_lag2": round(float(r_val), 4),
                "p_value": float(p_val),
            }
        )

    # Kiểm tra thêm tác động chéo phi tuyến: phần dư độ trễ đĩa theo mức tràn RAM ở t-2
    r_gc, p_gc = stats.pearsonr(resid[:, 2], np.maximum(0.0, x_prev2[:, 1] - 0.45))

    return {
        "shape": list(series.shape),
        "dtype": str(series.dtype),
        "nan_count": int(np.isnan(series).sum()),
        "inf_count": int(np.isinf(series).sum()),
        "mean": [round(float(v), 4) for v in np.mean(series, axis=0)],
        "std": [round(float(v), 4) for v in stds],
        "min": [round(float(v), 4) for v in np.min(series, axis=0)],
        "max": [round(float(v), 4) for v in np.max(series, axis=0)],
        "lag1_ols_mse": round(float(np.mean(resid ** 2)), 4),
        "resid_vs_own_lag2": lag2_corrs,
        "disk_resid_vs_mem_lag2_spill": {
            "r": round(float(r_gc), 4),
            "p_value": float(p_gc),
        },
        "_resid": resid,
        "_x_prev2": x_prev2,
    }


def plot_diagnostics(
    s_m1: np.ndarray,
    s_nm: np.ndarray,
    diag_m1: dict[str, Any],
    diag_nm: dict[str, Any],
) -> None:
    """Vẽ biểu đồ chuỗi thời gian và biểu đồ phần dư so với quá khứ t-2."""
    plt.rcParams["axes.unicode_minus"] = False

    # Hình 1: Diễn biến 180 mốc đầu tiên (tương ứng 15 giờ vận hành)
    fig, axes = plt.subplots(2, 1, figsize=(11, 6.5), sharex=True)
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
    for idx, col in enumerate(COLUMNS):
        axes[0].plot(s_m1[:180, idx], label=col, lw=1.2, color=colors[idx])
        axes[1].plot(s_nm[:180, idx], label=col, lw=1.2, color=colors[idx])

    axes[0].set_title(
        "Kịch bản 1: Cloud Telemetry Stateless (Chuẩn Markov bậc 1 — H0 Đúng, 180 mốc đầu)"
    )
    axes[0].set_ylabel("Độ lệch chuẩn hóa")
    axes[0].legend(loc="upper right", ncol=4, fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].set_title(
        "Kịch bản 2: Cloud Telemetry Batch + GC/Disk Spill trễ t-2 (Vi phạm Markov bậc 1 — H0 Sai)"
    )
    axes[1].set_xlabel("Bước thời gian t (mỗi bước = 5 phút)")
    axes[1].set_ylabel("Độ lệch chuẩn hóa")
    axes[1].legend(loc="upper right", ncol=4, fontsize=8)
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "fig1_cloud_trajectories.png"), dpi=200)
    plt.close(fig)

    # Hình 2: So sánh phần dư sau khi biết X_{t-1} theo quá khứ X_{t-2}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    pairs = [
        ("Kịch bản 1: Markov bậc 1 (Đúng H0)", diag_m1, "#2ca02c"),
        ("Kịch bản 2: Non-Markov + GC Spill (Vi phạm H0)", diag_nm, "#d62728"),
    ]
    for col_idx, (title, diag, color) in enumerate(pairs):
        x2_mem = diag["_x_prev2"][:, 1]
        e_mem = diag["_resid"][:, 1]
        r_m = diag["resid_vs_own_lag2"][1]["r_resid_vs_lag2"]
        p_m = diag["resid_vs_own_lag2"][1]["p_value"]

        ax_top = axes[0, col_idx]
        ax_top.scatter(x2_mem, e_mem, s=12, alpha=0.5, color=color)
        slope, intercept = np.polyfit(x2_mem, e_mem, 1)
        x_line = np.linspace(np.min(x2_mem), np.max(x2_mem), 100)
        ax_top.plot(
            x_line,
            slope * x_line + intercept,
            color="#111111",
            lw=2.0,
            label=f"r = {r_m:.3f}, p = {p_m:.2e}",
        )
        ax_top.axhline(0.0, color="gray", ls="--", lw=1.0)
        ax_top.set_title(f"{title}\nPhần dư mem_heap(t) theo quá khứ mem_heap(t-2)")
        ax_top.set_xlabel("mem_heap_dev(t-2)")
        ax_top.set_ylabel("Phần dư e_t sau khi biết X(t-1)")
        ax_top.legend(fontsize=8)
        ax_top.grid(alpha=0.3)

        x2_spill = np.maximum(0.0, diag["_x_prev2"][:, 1] - 0.45)
        e_disk = diag["_resid"][:, 2]
        r_g = diag["disk_resid_vs_mem_lag2_spill"]["r"]
        p_g = diag["disk_resid_vs_mem_lag2_spill"]["p_value"]

        ax_bot = axes[1, col_idx]
        ax_bot.scatter(x2_spill, e_disk, s=12, alpha=0.5, color=color)
        if np.std(x2_spill) > 1e-8:
            s2, i2 = np.polyfit(x2_spill, e_disk, 1)
            xl2 = np.linspace(np.min(x2_spill), np.max(x2_spill), 100)
            ax_bot.plot(
                xl2,
                s2 * xl2 + i2,
                color="#111111",
                lw=2.0,
                label=f"r = {r_g:.3f}, p = {p_g:.2e}",
            )
        ax_bot.axhline(0.0, color="gray", ls="--", lw=1.0)
        ax_bot.set_title("Hiệu ứng phi tuyến: Phần dư disk_io_wait(t) theo spill RAM(t-2)")
        ax_bot.set_xlabel("max(0, mem_heap_dev(t-2) - 0.45)")
        ax_bot.set_ylabel("Phần dư disk_io_wait(t)")
        ax_bot.legend(fontsize=8)
        ax_bot.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        os.path.join(FIG_DIR, "fig2_cloud_residual_lag2_diagnostics.png"),
        dpi=200,
    )
    plt.close(fig)


def main() -> None:
    """Chạy Bước 1: Sinh 2 file CSV dữ liệu thô, xuất JSON kiểm tra và vẽ biểu đồ."""
    os.makedirs(RAW_DATA_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    s_m1, meta_m1 = generate_cloud_markov1()
    s_nm, meta_nm = generate_cloud_non_markov()

    diag_m1 = diagnose_series(s_m1, "cloud_markov1")
    diag_nm = diagnose_series(s_nm, "cloud_non_markov")

    # Gắn cột mốc thời gian 5 phút để giống định dạng log thu thập thực tế
    timestamps = pd.date_range(start="2026-01-01 00:00:00", periods=T_OBS, freq="5min")
    df_m1 = pd.DataFrame(s_m1, columns=COLUMNS)
    df_m1.insert(0, "timestamp", timestamps)
    df_nm = pd.DataFrame(s_nm, columns=COLUMNS)
    df_nm.insert(0, "timestamp", timestamps)

    path_m1 = os.path.join(RAW_DATA_DIR, "cloud_markov1_raw.csv")
    path_nm = os.path.join(RAW_DATA_DIR, "cloud_non_markov_raw.csv")
    df_m1.to_csv(path_m1, index=False)
    df_nm.to_csv(path_nm, index=False)

    plot_diagnostics(s_m1, s_nm, diag_m1, diag_nm)

    # Bỏ các mảng tạm trước khi ghi ra file JSON
    clean_diag_m1 = {k: v for k, v in diag_m1.items() if not k.startswith("_")}
    clean_diag_nm = {k: v for k, v in diag_nm.items() if not k.startswith("_")}

    report = {
        "domain": "Cloud / Big Data Telemetry (Apache Spark / Kubernetes Cluster)",
        "sampling_interval": "5 minutes",
        "columns": COLUMNS,
        "datasets": {
            "cloud_markov1": {"meta": meta_m1, "diagnostics": clean_diag_m1},
            "cloud_non_markov": {"meta": meta_nm, "diagnostics": clean_diag_nm},
        },
    }
    report_path = os.path.join(DATA_SOURCING_DIR, "generation_diagnostics.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("=== HOÀN TẤT BƯỚC 1: SINH DỮ LIỆU CLOUD TELEMETRY ===")
    print(f"Đã lưu: {path_m1} -> kích thước={s_m1.shape}, rho={meta_m1['spectral_radius_linear']}")
    print(f"Đã lưu: {path_nm} -> kích thước={s_nm.shape}, rho={meta_nm['spectral_radius_linear']}, "
          f"tỷ lệ kích hoạt GC={meta_nm['gc_trigger_rate']:.1%}")
    print(f"Báo cáo kiểm tra: {report_path}")


if __name__ == "__main__":
    main()
