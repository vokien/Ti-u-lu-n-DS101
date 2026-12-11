"""Bước 3 (Thành viên 3): Chạy kiểm định tính chất Markov bậc 1 trên dữ liệu Cloud Telemetry.

Sử dụng trực tiếp module kiểm định của Thành viên 2 (không chỉnh sửa file gốc):
    `Thanh_vien_2_Phan_cong/Thanh_vien_2_Thuc_nghiem/kaggle/markov_test_kaggle.py`

Hỗ trợ 3 chế độ chạy:
1. `--mode core-check` (Chạy trên máy WSL không cần TensorFlow):
   Chạy lõi thống kê Doubly Robust của Thành viên 2 (`build_lagged_basis`,
   `compute_lam_matrices`, `compute_s_hat`, `compute_sigma_q`,
   `bootstrap_p_value_and_cv`) với đủ tham số bài báo (L=3, B=1000, M=100,
   Q=10, bootstrap=1000, alpha=0.05) kết hợp 2 bộ sinh điều kiện: tuyến tính
   Gaussian và mạng MLP phi tuyến.
2. `--mode fast` (Cần TensorFlow 2.x):
   Chạy thử nhanh quy trình `run_real_cv` + `run_real_test` (B=100, M=20,
   n_iter=200, cv_numk=[1, 3]).
3. `--mode full` (Cần TensorFlow 2.x — dùng trên Colab/Kaggle):
   Chạy cấu hình MDN chính thức theo bài báo: L=3, B=1000, M=100, Q=10,
   lr=0.005, num_h=40, n_iter=6000, cv_numk=[1, 3, 5, 7], bootstrap=1000.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.neural_network import MLPRegressor

EXP_DIR = os.path.dirname(os.path.abspath(__file__))
TV3_ROOT = os.path.dirname(EXP_DIR)
REPO_ROOT = os.path.dirname(TV3_ROOT)
PROCESSED_DIR = os.path.join(TV3_ROOT, "Processed_Data")
KAGGLE_DIR = os.path.join(
    REPO_ROOT,
    "Thanh_vien_2_Phan_cong",
    "Thanh_vien_2_Thuc_nghiem",
    "kaggle",
)

if KAGGLE_DIR not in sys.path:
    sys.path.insert(0, KAGGLE_DIR)

from markov_test_kaggle import MarkovTestConfig  # noqa: E402
from markov_test_kaggle import bootstrap_p_value_and_cv  # noqa: E402
from markov_test_kaggle import build_lagged_basis  # noqa: E402
from markov_test_kaggle import compute_lam_matrices  # noqa: E402
from markov_test_kaggle import compute_s_hat  # noqa: E402
from markov_test_kaggle import compute_sigma_q  # noqa: E402
from markov_test_kaggle import run_real_cv  # noqa: E402
from markov_test_kaggle import run_real_test  # noqa: E402


DATASETS = [
    {
        "id": "Cloud_Markov1_Stateless",
        "file": "cloud_markov1.npy",
        "description": "Cloud Telemetry Stateless (Chuẩn Markov bậc 1 — H0 Đúng)",
        "expected_reject": False,
    },
    {
        "id": "Cloud_NonMarkov_GCSpill",
        "file": "cloud_non_markov.npy",
        "description": "Cloud Telemetry Batch + GC/Disk Spill t-2 (Vi phạm Markov bậc 1 — H0 Sai)",
        "expected_reject": True,
    },
]


def _fit_and_sample_generator(
    z_tr: np.ndarray,
    x_tr: np.ndarray,
    z_ev: np.ndarray,
    n_gen: int,
    generator_type: str,
    rng: np.random.Generator,
) -> np.ndarray:
    """Huấn luyện bộ sinh điều kiện 1 bước (tuyến tính hoặc MLP) rồi lấy mẫu Monte Carlo."""
    chunk_len, _ = z_ev.shape
    x_dims = x_tr.shape[1]

    if generator_type == "linear_gaussian":
        design_tr = np.column_stack([np.ones(z_tr.shape[0]), z_tr])
        beta, _, _, _ = np.linalg.lstsq(design_tr, x_tr, rcond=None)
        res = x_tr - design_tr @ beta
        cov = np.cov(res, rowvar=False)
        design_ev = np.column_stack([np.ones(chunk_len), z_ev])
        mean_ev = design_ev @ beta
        noise = rng.multivariate_normal(np.zeros(x_dims), cov, size=(chunk_len, n_gen))
        return mean_ev[:, None, :] + noise

    if generator_type == "mlp_residual":
        model = MLPRegressor(
            hidden_layer_sizes=(32, 16),
            activation="tanh",
            alpha=1e-2,
            max_iter=500,
            random_state=int(rng.integers(0, 100000)),
            early_stopping=False,
        )
        model.fit(z_tr, x_tr)
        res = x_tr - model.predict(z_tr)
        mean_ev = model.predict(z_ev)
        # Bốc mẫu ngẫu nhiên có hoàn lại từ phần dư thực nghiệm
        idx = rng.integers(0, res.shape[0], size=(chunk_len, n_gen))
        return mean_ev[:, None, :] + res[idx]

    raise ValueError(f"Không hỗ trợ loại bộ sinh: {generator_type}")


def run_local_dr_core_test(
    series: np.ndarray,
    generator_type: str = "linear_gaussian",
    n_proj: int = 1000,
    n_gen: int = 100,
    max_lag_q: int = 10,
    bootstrap_reps: int = 1000,
    alpha: float = 0.05,
    seed: int = 2026,
) -> dict[str, Any]:
    """Chạy lõi kiểm định Doubly Robust của Thành viên 2 bằng bộ sinh chạy trên CPU thường."""
    t0 = time.time()
    rng = np.random.default_rng(seed)
    n_obs, x_dims = series.shape
    chunks = 3
    test_lag = 1
    chunk_len = int(n_obs / chunks)
    n_eval = chunks - 1
    z_ls = build_lagged_basis(series, test_lag)
    x_ls = series

    np.random.seed(7)  # Giữ đúng seed chiếu ngẫu nhiên như trong markov_test_kaggle.py
    uv = [
        np.random.randn(n_proj, x_dims),
        np.random.randn(n_proj, x_dims),
    ]
    char_values = [
        np.zeros((n_eval, chunk_len, n_proj), dtype=np.float64)
        for _ in range(4)
    ]

    for n_idx in range(n_eval):
        end_tr = int((n_idx + 1) * chunk_len)
        end_ev = int((n_idx + 2) * chunk_len)

        # Dữ liệu cho bộ sinh xuôi (t -> t+1) và bộ sinh ngược (t+1 -> t)
        f_z = z_ls[:end_tr, :][: int(end_tr - test_lag), :]
        f_x = x_ls[:end_tr, :][test_lag:end_tr, :]
        b_z = z_ls[:end_tr, :][1 : int(end_tr - test_lag + 1), :]
        b_x = x_ls[:end_tr, :][: int(end_tr - test_lag), :]
        z_test = z_ls[end_tr:end_ev, :]

        sim_f = _fit_and_sample_generator(f_z, f_x, z_test, n_gen, generator_type, rng)
        sim_b = _fit_and_sample_generator(b_z, b_x, z_test, n_gen, generator_type, rng)

        # Tính hàm đặc trưng thực nghiệm (cos, sin) trên đoạn đánh giá
        base_f = np.matmul(sim_f, uv[0].T)
        char_values[0][n_idx] = np.mean(np.cos(base_f), axis=1)
        char_values[2][n_idx] = np.mean(np.sin(base_f), axis=1)

        base_b = np.matmul(sim_b, uv[1].T)
        char_values[1][n_idx] = np.mean(np.cos(base_b), axis=1)
        char_values[3][n_idx] = np.mean(np.sin(base_b), axis=1)

    series_eval = np.asarray(
        [
            series[int((n_idx + 1) * chunk_len) : int((n_idx + 2) * chunk_len), :]
            for n_idx in range(n_eval)
        ],
        dtype=np.float64,
    )
    lam = compute_lam_matrices(
        char_values[0],
        char_values[1],
        char_values[2],
        char_values[3],
        series_eval,
        uv,
        test_lag,
        max_lag_q,
    )
    sigma_q_s = compute_sigma_q(lam)
    s_hat_val = compute_s_hat(lam, dims=[n_eval, chunk_len], j=test_lag)
    p_val, c_alpha, _ = bootstrap_p_value_and_cv(
        sigma_q_s,
        rep_times=bootstrap_reps,
        test_stat=s_hat_val,
        alpha=alpha,
    )
    elapsed = time.time() - t0
    return {
        "generator": generator_type,
        "p_value": round(float(p_val), 4),
        "s_hat": round(float(s_hat_val), 4),
        "c_alpha": round(float(c_alpha), 4),
        "reject_h0": bool(p_val <= alpha),
        "elapsed_sec": round(elapsed, 2),
    }


def run_tf_mdn_mode(fast: bool) -> list[dict[str, Any]]:
    """Chạy quy trình MDN TensorFlow 2.x đầy đủ (`run_real_cv` -> `run_real_test`)."""
    records = []
    for ds in DATASETS:
        npy_path = os.path.join(PROCESSED_DIR, ds["file"])
        series = np.load(npy_path).astype(np.float64)
        cfg = MarkovTestConfig(
            n_obs=series.shape[0],
            x_dims=series.shape[1],
            test_lag=1,
            chunks=3,
            n_proj=100 if fast else 1000,
            n_gen=20 if fast else 100,
            max_lag_q=10,
            lr=0.005,
            num_h=40,
            n_iter=200 if fast else 6000,
            cv_numk=[1, 3] if fast else [1, 3, 5, 7],
            bootstrap_reps=200 if fast else 1000,
            alpha=0.05,
        )
        print(f"=== Đang chạy TF2 MDN trên {ds['id']} shape={series.shape} (fast={fast}) ===")
        t_cv = time.time()
        k_fwd, k_bwd = run_real_cv(cfg, series)
        cv_sec = round(time.time() - t_cv, 2)

        cfg.k_forward = k_fwd
        cfg.k_backward = k_bwd
        res = run_real_test(cfg, series)

        row = {
            "id": ds["id"],
            "file": ds["file"],
            "description": ds["description"],
            "T": int(series.shape[0]),
            "d": int(series.shape[1]),
            "k_forward": int(k_fwd),
            "k_backward": int(k_bwd),
            "s_hat": round(float(res["s_hat"]), 4),
            "c_alpha": round(float(res["c_alpha"]), 4),
            "p_value": round(float(res["p_value"]), 4),
            "reject_h0": bool(res["reject_h0"]),
            "expected_reject": ds["expected_reject"],
            "matches_ground_truth": bool(res["reject_h0"]) == ds["expected_reject"],
            "conclusion": (
                "Bác bỏ H0 (Vi phạm Markov bậc 1)"
                if res["reject_h0"]
                else "Chấp nhận H0 (Thỏa mãn Markov bậc 1)"
            ),
            "cv_sec": cv_sec,
            "test_sec": float(res["elapsed_sec"]),
        }
        records.append(row)
        print("Kết quả:", row)
    return records


def plot_results(records: list[dict[str, Any]], title: str, out_path: str) -> None:
    """Vẽ biểu đồ cột so sánh p-value với ngưỡng ý nghĩa alpha = 0.05."""
    plt.rcParams["axes.unicode_minus"] = False
    labels = [r["label"] for r in records]
    pvals = [r["p_value"] for r in records]
    colors = ["#d62728" if r["reject_h0"] else "#2ca02c" for r in records]

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    bars = ax.bar(labels, pvals, color=colors, width=0.52)
    ax.axhline(0.05, color="#111111", ls="--", lw=1.6, label="Ngưỡng ý nghĩa alpha = 0.05")
    for bar, p_val in zip(bars, pvals):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.02,
            f"p = {p_val:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_ylim(0.0, max(1.08, max(pvals) + 0.14))
    ax.set_ylabel("p-value (Kiểm định Markov bậc 1)")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=10)
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    """Hàm chính nhận tham số dòng lệnh và chạy kiểm định."""
    parser = argparse.ArgumentParser(
        description="Chạy kiểm định Markov bậc 1 cho Thành viên 3 bằng pipeline của Thành viên 2."
    )
    parser.add_argument(
        "--mode",
        choices=["core-check", "fast", "full"],
        default="core-check",
        help="core-check (không cần TF), fast (test nhanh TF), full (MDN TF2 chuẩn bài báo).",
    )
    args = parser.parse_args()

    if args.mode == "core-check":
        records = []
        plot_items = []
        for ds in DATASETS:
            npy_path = os.path.join(PROCESSED_DIR, ds["file"])
            series = np.load(npy_path).astype(np.float64)
            res_lin = run_local_dr_core_test(series, generator_type="linear_gaussian", seed=2026)
            res_mlp = run_local_dr_core_test(series, generator_type="mlp_residual", seed=2027)

            entry = {
                "id": ds["id"],
                "file": ds["file"],
                "description": ds["description"],
                "T": int(series.shape[0]),
                "d": int(series.shape[1]),
                "expected_reject": ds["expected_reject"],
                "tv2_dr_core_linear_gaussian": res_lin,
                "tv2_dr_core_mlp_nonlinear": res_mlp,
                "both_match_ground_truth": (
                    res_lin["reject_h0"] == ds["expected_reject"]
                    and res_mlp["reject_h0"] == ds["expected_reject"]
                ),
            }
            records.append(entry)
            plot_items.append(
                {
                    "label": f"{ds['id']}\n(Lõi DR + Linear)",
                    "p_value": res_lin["p_value"],
                    "reject_h0": res_lin["reject_h0"],
                }
            )
            plot_items.append(
                {
                    "label": f"{ds['id']}\n(Lõi DR + MLP)",
                    "p_value": res_mlp["p_value"],
                    "reject_h0": res_mlp["reject_h0"],
                }
            )
            print(f"=== {ds['id']} ===")
            print("  Lõi DR (Linear):", res_lin)
            print("  Lõi DR (MLP):   ", res_mlp)

        out_json = os.path.join(EXP_DIR, "results_local_core_check.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "mode": "core-check",
                    "pipeline_core": "Thanh_vien_2_Phan_cong/Thanh_vien_2_Thuc_nghiem/kaggle/markov_test_kaggle.py",
                    "hyperparams": {
                        "test_lag": 1,
                        "chunks": 3,
                        "n_proj": 1000,
                        "n_gen": 100,
                        "max_lag_q": 10,
                        "bootstrap_reps": 1000,
                        "alpha": 0.05,
                    },
                    "results": records,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        fig_path = os.path.join(EXP_DIR, "fig_tv3_local_core_pvalues.png")
        plot_results(
            plot_items,
            "Kiểm tra lõi Doubly Robust của TV2 trên Cloud Telemetry (L=3, B=1000, Q=10)",
            fig_path,
        )
        print(f"Đã lưu kết quả chạy tại máy: {out_json}")
        print(f"Đã lưu biểu đồ: {fig_path}")
        return

    # Chế độ dùng mạng MDN TensorFlow 2.x (`fast` hoặc `full`)
    records = run_tf_mdn_mode(fast=(args.mode == "fast"))
    out_json = os.path.join(EXP_DIR, "results.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(
            {
                "mode": args.mode,
                "pipeline": "markov_test_kaggle.py (TF 2.x MDN)",
                "results": records,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
    plot_items = [
        {"label": r["id"], "p_value": r["p_value"], "reject_h0": r["reject_h0"]}
        for r in records
    ]
    fig_path = os.path.join(EXP_DIR, "fig_tv3_mdn_pvalues.png")
    plot_results(
        plot_items,
        f"Kết quả kiểm định Markov bậc 1 (MDN TF 2.x — {args.mode}) trên Cloud Telemetry",
        fig_path,
    )
    print(f"Đã lưu kết quả MDN tại: {out_json}")
    print(f"Đã lưu biểu đồ: {fig_path}")


if __name__ == "__main__":
    main()
