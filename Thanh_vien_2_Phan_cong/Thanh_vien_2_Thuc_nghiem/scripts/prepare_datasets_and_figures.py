"""Prepare datasets, diagnostics, and figures for Member 2 (Stages 2-3).

Generates Stage 2 toy VAR(1)/VAR(2) series and Stage 3 paper
reproduction datasets (7cityMonth Temperature and VAR(3) Model 1), along
with diagnostic metrics and PNG figures.
"""

# 1. Standard library imports
import json
import os

# 2. Third-party imports
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figures")
REPO_DATA_PATH = os.path.join(
    os.path.dirname(BASE_DIR),
    "markov_test",
    "data",
    "7cityMonth.dat",
)


def compute_companion_spectral_radius(mats: list) -> float:
    """Compute spectral radius of the VAR(p) companion matrix.

    Args:
        mats (list): List of coefficient matrices [A1, A2, ..., Ap],
            each of shape (d, d).

    Returns:
        float: Maximum modulus among companion matrix eigenvalues.
    """
    p = len(mats)
    d = mats[0].shape[0]
    top_row = np.concatenate(mats, axis=1)
    if p == 1:
        companion = top_row
    else:
        eye_block = np.eye(d * (p - 1))
        zero_block = np.zeros((d * (p - 1), d))
        bottom = np.concatenate([eye_block, zero_block], axis=1)
        companion = np.concatenate([top_row, bottom], axis=0)
    eigvals = np.linalg.eigvals(companion)
    return float(np.max(np.abs(eigvals)))


def simulate_var_process(
        mats: list,
        n_obs: int,
        burn_in: int,
        nstd: float,
        seed: int) -> np.ndarray:
    """Simulate a stationary d-dimensional VAR(p) Gaussian process.

    Args:
        mats (list): Coefficient matrices [A1, ..., Ap] of shape (d, d).
        n_obs (int): Number of output observations after burn-in.
        burn_in (int): Number of initial observations to discard.
        nstd (float): Noise variance multiplier on the identity cov.
        seed (int): NumPy random seed for reproducibility.

    Returns:
        np.ndarray: Simulated time series of shape (n_obs, d).
    """
    rng = np.random.default_rng(seed)
    p = len(mats)
    d = mats[0].shape[0]
    total_len = n_obs + burn_in
    cov = nstd * np.eye(d)
    mu = np.zeros(d)

    series = np.zeros((total_len, d), dtype=np.float64)
    series[:p, :] = rng.multivariate_normal(mu, cov, size=p)
    noise = rng.multivariate_normal(mu, cov, size=total_len)

    for t in range(p, total_len):
        val = np.zeros(d, dtype=np.float64)
        for lag_idx, mat in enumerate(mats, start=1):
            val += mat @ series[t - lag_idx, :]
        series[t, :] = val + noise[t, :]

    return series[burn_in:, :]


def simulate_paper_var3(seed: int = 0) -> tuple:
    """Replicate Model 1 VAR(3) from markov_test/MDN_VAR_CV.py exactly.

    Args:
        seed (int): Legacy NumPy random seed used by MDN_VAR_CV.py.

    Returns:
        tuple: (series of shape (500, 3), spectral_radius).
    """
    a1 = np.array([
        [0.5, -0.2, -0.2],
        [-0.2, 0.5, -0.2],
        [-0.2, -0.2, 0.5],
    ])
    a2 = np.array([
        [-0.5, 0.2, 0.2],
        [0.2, -0.5, 0.2],
        [0.2, 0.2, -0.5],
    ])
    a3 = np.array([
        [0.4, -0.1, -0.1],
        [-0.1, 0.4, -0.1],
        [-0.1, -0.1, 0.4],
    ])
    spec_rad = compute_companion_spectral_radius([a1, a2, a3])

    np.random.seed(seed)
    n_obs = 500
    first_t = 1000
    t_total = n_obs + first_t
    x_dims = 3
    nstd = 0.5
    lag = a1.shape[0]
    cov = nstd * np.eye(x_dims)
    mu = np.zeros(x_dims)

    series = np.random.multivariate_normal(mu, cov, lag)
    for k in range(t_total):
        if k >= lag:
            add_basis = (
                np.matmul(a1, series[[k - 1], :].T)
                + np.matmul(a2, series[[k - 2], :].T)
                + np.matmul(a3, series[[k - 3], :].T)
            )
            eps = np.random.multivariate_normal(mu, cov, 1)
            series = np.concatenate((series, add_basis.T + eps), axis=0)

    return series[first_t:t_total, :].astype(np.float64), spec_rad


def compute_var1_residual_diagnostics(
        series: np.ndarray,
        seed: int = 2026) -> dict:
    """Fit OLS 1-step VAR(1) model and test residual vs lag-2 link.

    Args:
        series (np.ndarray): Multivariate time series of shape (T, d).
        seed (int): Seed for 1-step simulated comparison draws.

    Returns:
        dict: OLS coefficients, residual correlations with lag-2, p-vals,
            and parametric 1-step conditional simulation samples/MSE.
    """
    x_prev = series[1:-1, :]
    x_prev2 = series[:-2, :]
    x_curr = series[2:, :]
    design = np.column_stack([np.ones(x_prev.shape[0]), x_prev])
    beta, _, _, _ = np.linalg.lstsq(design, x_curr, rcond=None)
    pred = design @ beta
    resid = x_curr - pred

    d = series.shape[1]
    lag2_corrs = []
    for j in range(d):
        r_val, p_val = stats.pearsonr(resid[:, j], x_prev2[:, j])
        lag2_corrs.append({
            "dim": int(j + 1),
            "r": float(r_val),
            "p_value": float(p_val),
        })

    rng = np.random.default_rng(seed + 1)
    resid_cov = np.cov(resid, rowvar=False)
    sim_step = pred + rng.multivariate_normal(
        np.zeros(d), resid_cov, size=pred.shape[0]
    )
    mse_one_step = float(np.mean((x_curr - pred) ** 2))
    r2_per_dim = [
        float(1.0 - np.var(resid[:, j]) / np.var(x_curr[:, j]))
        for j in range(d)
    ]

    return {
        "n_eval": int(x_curr.shape[0]),
        "mse_var1_fit": mse_one_step,
        "r2_var1_fit_per_dim": r2_per_dim,
        "resid_vs_lag2_corr": lag2_corrs,
        "x_prev": x_prev,
        "x_prev2": x_prev2,
        "x_curr": x_curr,
        "resid": resid,
        "sim_step": sim_step,
    }


def prepare_stage2() -> tuple:
    """Create Stage 2 VAR(1) and VAR(2) datasets and diagnostics.

    Returns:
        tuple: (var1, var2, diag_var1, diag_var2, stage2_summary).
    """
    a1 = np.array([[0.7, -0.2], [0.2, 0.6]], dtype=np.float64)
    b1 = np.array([[0.25, -0.1], [0.1, 0.25]], dtype=np.float64)
    b2 = np.array([[-0.55, 0.2], [-0.2, -0.55]], dtype=np.float64)

    rho_var1 = compute_companion_spectral_radius([a1])
    rho_var2 = compute_companion_spectral_radius([b1, b2])
    if rho_var1 >= 1.0 or rho_var2 >= 1.0:
        raise ValueError("Stage 2 VAR matrices must be stationary.")

    var1 = simulate_var_process(
        [a1], n_obs=600, burn_in=1000, nstd=0.5, seed=2026
    )
    var2 = simulate_var_process(
        [b1, b2], n_obs=600, burn_in=1000, nstd=0.5, seed=2026
    )

    np.save(os.path.join(DATA_DIR, "stage2_var1_markov.npy"), var1)
    np.save(os.path.join(DATA_DIR, "stage2_var2_nonmarkov.npy"), var2)
    pd.DataFrame(var1, columns=["X1", "X2"]).to_csv(
        os.path.join(DATA_DIR, "stage2_var1_markov.csv"), index=False
    )
    pd.DataFrame(var2, columns=["X1", "X2"]).to_csv(
        os.path.join(DATA_DIR, "stage2_var2_nonmarkov.csv"), index=False
    )

    diag1 = compute_var1_residual_diagnostics(var1, seed=2026)
    diag2 = compute_var1_residual_diagnostics(var2, seed=2027)

    summary = {
        "var1": {
            "shape": list(var1.shape),
            "spectral_radius": rho_var1,
            "mean": [float(v) for v in np.mean(var1, axis=0)],
            "std": [float(v) for v in np.std(var1, axis=0)],
            "mse_var1_fit": diag1["mse_var1_fit"],
            "r2_var1_fit_per_dim": diag1["r2_var1_fit_per_dim"],
            "resid_vs_lag2_corr": diag1["resid_vs_lag2_corr"],
        },
        "var2": {
            "shape": list(var2.shape),
            "spectral_radius": rho_var2,
            "mean": [float(v) for v in np.mean(var2, axis=0)],
            "std": [float(v) for v in np.std(var2, axis=0)],
            "mse_var1_fit": diag2["mse_var1_fit"],
            "r2_var1_fit_per_dim": diag2["r2_var1_fit_per_dim"],
            "resid_vs_lag2_corr": diag2["resid_vs_lag2_corr"],
        },
    }
    return var1, var2, diag1, diag2, summary


def prepare_stage3() -> tuple:
    """Prepare Stage 3 Temperature (7cityMonth) and VAR(3) datasets.

    Returns:
        tuple: (temp_raw, temp_clean, var3, stage3_summary).
    """
    df_temp = pd.read_csv(REPO_DATA_PATH, sep=" ", header=None)
    temp_raw = np.array(df_temp, dtype=np.float64)
    temp_clean = temp_raw.copy()

    n_months = 12
    n_years = temp_raw.shape[0] // n_months
    trend_ls = []
    for i in range(n_months):
        trend = np.zeros(temp_raw.shape[1], dtype=np.float64)
        for j in range(n_years):
            trend = trend + temp_raw[i + j * n_months, :]
        trend = trend / n_years
        trend_ls.append(trend)

    for i in range(n_months):
        for j in range(n_years):
            idx = i + j * n_months
            temp_clean[idx, :] = temp_clean[idx, :] - trend_ls[i]

    np.save(
        os.path.join(DATA_DIR, "stage3_temp_7city_deseasonalized.npy"),
        temp_clean,
    )

    var3, rho_var3 = simulate_paper_var3(seed=0)
    np.save(os.path.join(DATA_DIR, "stage3_var3_paper_seed0.npy"), var3)
    diag_var3 = compute_var1_residual_diagnostics(var3, seed=0)

    summary = {
        "temperature_7city": {
            "shape": list(temp_clean.shape),
            "n_years": int(n_years),
            "raw_mean": [float(v) for v in np.mean(temp_raw, axis=0)],
            "raw_std": [float(v) for v in np.std(temp_raw, axis=0)],
            "clean_mean": [float(v) for v in np.mean(temp_clean, axis=0)],
            "clean_std": [float(v) for v in np.std(temp_clean, axis=0)],
            "nan_count": int(np.isnan(temp_clean).sum()),
        },
        "paper_var3_seed0": {
            "shape": list(var3.shape),
            "spectral_radius": rho_var3,
            "mean": [float(v) for v in np.mean(var3, axis=0)],
            "std": [float(v) for v in np.std(var3, axis=0)],
            "nan_count": int(np.isnan(var3).sum()),
            "resid_vs_lag2_corr": diag_var3["resid_vs_lag2_corr"],
        },
    }
    return temp_raw, temp_clean, var3, summary


def plot_member2_figures(
        var1: np.ndarray,
        var2: np.ndarray,
        diag1: dict,
        diag2: dict,
        temp_raw: np.ndarray,
        temp_clean: np.ndarray) -> None:
    """Generate and save Stage 2 and Stage 3 PNG figures.

    Args:
        var1 (np.ndarray): Stage 2 VAR(1) series.
        var2 (np.ndarray): Stage 2 VAR(2) series.
        diag1 (dict): Stage 2 VAR(1) residual diagnostics.
        diag2 (dict): Stage 2 VAR(2) residual diagnostics.
        temp_raw (np.ndarray): Raw 7-city temperature array.
        temp_clean (np.ndarray): Deseasonalized 7-city temperature array.
    """
    plt.rcParams["axes.unicode_minus"] = False

    # Figure 1: Stage 2 trajectories
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    pd.DataFrame(var1[:150, :], columns=["Chiều 1 (X1)", "Chiều 2 (X2)"]).plot(
        ax=axes[0], lw=1.3, color=["#1f77b4", "#ff7f0e"]
    )
    axes[0].set_title(
        "Chuỗi 1: VAR(1) - Thỏa mãn Markov bậc 1 (150 bước đầu)"
    )
    axes[0].set_ylabel("Giá trị")
    axes[0].grid(alpha=0.3)

    pd.DataFrame(var2[:150, :], columns=["Chiều 1 (X1)", "Chiều 2 (X2)"]).plot(
        ax=axes[1], lw=1.3, color=["#1f77b4", "#ff7f0e"]
    )
    axes[1].set_title(
        "Chuỗi 2: VAR(2) - Vi phạm Markov bậc 1 do phụ thuộc $X_{t-2}$"
    )
    axes[1].set_xlabel("Bước thời gian t")
    axes[1].set_ylabel("Giá trị")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(
        os.path.join(FIG_DIR, "fig1_stage2_trajectories.png"), dpi=200
    )
    plt.close(fig)

    # Figure 2: Stage 2 visual intuition
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    pairs = [
        ("Chuỗi 1: VAR(1) (Đúng H0)", diag1),
        ("Chuỗi 2: VAR(2) (Vi phạm H0)", diag2),
    ]
    for col_idx, (title_prefix, diag) in enumerate(pairs):
        ax_top = axes[0, col_idx]
        x_p = diag["x_prev"][:250, 0]
        x_c = diag["x_curr"][:250, 0]
        x_s = diag["sim_step"][:250, 0]
        ax_top.scatter(
            x_p,
            x_c,
            s=16,
            alpha=0.65,
            color="#1f77b4",
            label="Thực tế $X_t$",
        )
        ax_top.scatter(
            x_p,
            x_s,
            s=16,
            alpha=0.55,
            marker="^",
            color="#d62728",
            label="Giả lập từ $X_{t-1}$",
        )
        ax_top.set_title(
            f"{title_prefix}\nPhân bố $X_t$ vs. $X_{{t-1}}$ (chiều 1)"
        )
        ax_top.set_xlabel("Hiện tại $X_{t-1, 1}$")
        ax_top.set_ylabel("Tương lai $X_{t, 1}$")
        ax_top.legend(fontsize=8)
        ax_top.grid(alpha=0.3)

        ax_bot = axes[1, col_idx]
        x_lag2 = diag["x_prev2"][:, 0]
        res1 = diag["resid"][:, 0]
        r_val = diag["resid_vs_lag2_corr"][0]["r"]
        p_val = diag["resid_vs_lag2_corr"][0]["p_value"]
        ax_bot.scatter(x_lag2, res1, s=12, alpha=0.5, color="#2ca02c")
        slope, intercept = np.polyfit(x_lag2, res1, 1)
        x_line = np.linspace(np.min(x_lag2), np.max(x_lag2), 100)
        ax_bot.plot(
            x_line,
            slope * x_line + intercept,
            color="#111111",
            lw=2.0,
            label=f"Xu hướng tuyến tính (r = {r_val:.3f}, p = {p_val:.2e})",
        )
        ax_bot.axhline(0.0, color="gray", ls="--", lw=1.0)
        ax_bot.set_title(
            "Phần dư sau khi biết $X_{t-1}$ theo quá khứ $X_{t-2}$"
        )
        ax_bot.set_xlabel("Quá khứ $X_{t-2, 1}$")
        ax_bot.set_ylabel("Phần dư $e_{t, 1}$")
        ax_bot.legend(fontsize=8)
        ax_bot.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(
        os.path.join(FIG_DIR, "fig2_stage2_markov_intuition.png"), dpi=200
    )
    plt.close(fig)

    # Figure 3: Stage 3 7cityMonth Temperature raw vs deseasonalized
    city_cols = [f"TP {i}" for i in range(1, 8)]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    pd.DataFrame(temp_raw[:180, :3], columns=city_cols[:3]).plot(
        ax=axes[0], lw=1.1
    )
    axes[0].set_title(
        "Dữ liệu Temperature gốc (7cityMonth.dat - 3 thành phố đầu, 15 năm)"
    )
    axes[0].set_ylabel("Nhiệt độ (C)")
    axes[0].grid(alpha=0.3)

    pd.DataFrame(temp_clean[:180, :3], columns=city_cols[:3]).plot(
        ax=axes[1], lw=1.1
    )
    axes[1].set_title(
        "Dữ liệu sau khi khử mùa vụ 12 tháng (chuẩn đầu vào REAL.py)"
    )
    axes[1].set_xlabel("Tháng (từ 01/1954)")
    axes[1].set_ylabel("Phần dư nhiệt độ (C)")
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(
        os.path.join(FIG_DIR, "fig3_stage3_temp_7city.png"), dpi=200
    )
    plt.close(fig)


def main() -> None:
    """Run Stage 2 and Stage 3 dataset preparation and figure plotting."""
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)

    var1, var2, diag1, diag2, s2_summary = prepare_stage2()
    temp_raw, temp_clean, var3, s3_summary = prepare_stage3()

    plot_member2_figures(var1, var2, diag1, diag2, temp_raw, temp_clean)

    full_summary = {
        "stage2": s2_summary,
        "stage3": s3_summary,
    }
    summary_path = os.path.join(DATA_DIR, "dataset_summary.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(full_summary, f, ensure_ascii=False, indent=2)

    print("Stage 2 VAR(1) shape:", var1.shape, "NaN:", np.isnan(var1).sum())
    print("Stage 2 VAR(2) shape:", var2.shape, "NaN:", np.isnan(var2).sum())
    print("Stage 3 Temp shape:", temp_clean.shape,
          "NaN:", np.isnan(temp_clean).sum())
    print("Stage 3 VAR(3) shape:", var3.shape, "NaN:", np.isnan(var3).sum())
    print("Saved summary to:", summary_path)


if __name__ == "__main__":
    main()
