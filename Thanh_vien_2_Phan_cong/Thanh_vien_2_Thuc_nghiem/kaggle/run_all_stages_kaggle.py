"""Sequential Kaggle runner for Member 2 Markov tests (Stages 2 & 3).

Executes the four lag-1 MDN Markov property tests (`test_lag = 1`),
saves CSV/JSON tables and `fig_kaggle_pvalues.png`, and packages all
artifacts into `results_tv2.zip` for one-click download on Kaggle.
"""

# 1. Standard library imports
import argparse
import json
import os
import zipfile

# 2. Third-party imports
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# 3. Local imports
from markov_test_kaggle import MarkovTestConfig
from markov_test_kaggle import run_real_cv
from markov_test_kaggle import run_real_test


EXPERIMENTS = [
    {
        "id": "Stage2_VAR1_Markov",
        "stage": "Chang 2 (Minh hoa H0 dung)",
        "file": "stage2_var1_markov.npy",
        "num_h": 20,
        "expected": "Chap nhan H0",
    },
    {
        "id": "Stage2_VAR2_NonMarkov",
        "stage": "Chang 2 (Minh hoa H0 sai)",
        "file": "stage2_var2_nonmarkov.npy",
        "num_h": 20,
        "expected": "Bac bo H0",
    },
    {
        "id": "Stage3_Temp_7City",
        "stage": "Chang 3 (Paper: 7cityMonth)",
        "file": "stage3_temp_7city_deseasonalized.npy",
        "num_h": 40,
        "expected": "Chap nhan H0 (paper p=0.110)",
    },
    {
        "id": "Stage3_VAR3_PaperSeed0",
        "stage": "Chang 3 (Paper: Model 1 VAR3)",
        "file": "stage3_var3_paper_seed0.npy",
        "num_h": 20,
        "expected": "Bac bo H0",
    },
]


def resolve_default_data_dir() -> str:
    """Find default directory containing the five prepared .npy datasets.

    Returns:
        str: Absolute path to data directory.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    local_data = os.path.join(os.path.dirname(here), "data")
    if os.path.isdir(local_data):
        return local_data

    kaggle_input = "/kaggle/input"
    if os.path.isdir(kaggle_input):
        for root, _, files in os.walk(kaggle_input):
            if "stage3_temp_7city_deseasonalized.npy" in files:
                return root
    return here


def plot_pvalue_summary(df: pd.DataFrame, out_path: str) -> None:
    """Create summary bar chart comparing p-values against alpha = 0.05.

    Args:
        df (pd.DataFrame): Results dataframe from `run_all_stages`.
        out_path (str): Destination PNG path.
    """
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(9, 4.8))
    colors = [
        "#d62728" if rej else "#2ca02c" for rej in df["reject_h0"]
    ]
    bars = ax.bar(df["id"], df["p_value"], color=colors, width=0.55)
    ax.axhline(
        0.05,
        color="#111111",
        ls="--",
        lw=1.5,
        label="Ngưỡng ý nghĩa alpha = 0.05",
    )
    for bar, p_val in zip(bars, df["p_value"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            bar.get_height() + 0.015,
            f"{p_val:.4f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    ax.set_ylim(0.0, max(1.08, float(df["p_value"].max()) + 0.12))
    ax.set_ylabel("p-value (Markov bậc 1)")
    ax.set_title("Kết quả kiểm định Markov bậc 1 (MDN) trên Kaggle")
    ax.tick_params(axis="x", rotation=15)
    ax.legend()
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def run_all(
        data_dir: str,
        output_dir: str,
        fast_check: bool = False) -> pd.DataFrame:
    """Run all four Markov order-1 experiments sequentially and save outputs.

    Args:
        data_dir (str): Directory containing prepared `.npy` arrays.
        output_dir (str): Directory where summary files & zip are saved.
        fast_check (bool): Use reduced steps/draws for smoke testing.

    Returns:
        pd.DataFrame: Summary results table for all five experiments.
    """
    os.makedirs(output_dir, exist_ok=True)
    records = []

    for exp in EXPERIMENTS:
        npy_path = os.path.join(data_dir, exp["file"])
        series = np.load(npy_path).astype(np.float64)
        n_obs, x_dims = series.shape

        cfg = MarkovTestConfig(
            n_obs=n_obs,
            x_dims=x_dims,
            test_lag=1,
            chunks=3,
            n_proj=100 if fast_check else 1000,
            n_gen=20 if fast_check else 100,
            max_lag_q=10,
            lr=0.005,
            num_h=exp["num_h"],
            n_iter=200 if fast_check else 6000,
            cv_numk=[1, 3] if fast_check else [1, 3, 5, 7],
            bootstrap_reps=200 if fast_check else 1000,
            alpha=0.05,
        )

        print(f"=== Running {exp['id']} shape={series.shape} "
              f"(fast_check={fast_check}) ===")
        k_fwd, k_bwd = run_real_cv(cfg, series)
        cfg.k_forward = k_fwd
        cfg.k_backward = k_bwd
        res = run_real_test(cfg, series)

        row = {
            "id": exp["id"],
            "stage": exp["stage"],
            "T": int(n_obs),
            "d": int(x_dims),
            "num_h": int(cfg.num_h),
            "n_iter": int(cfg.n_iter),
            "k_forward": int(res["k_forward"]),
            "k_backward": int(res["k_backward"]),
            "s_hat": round(float(res["s_hat"]), 4),
            "c_alpha": round(float(res["c_alpha"]), 4),
            "p_value": float(res["p_value"]),
            "reject_h0": bool(res["reject_h0"]),
            "conclusion": (
                "Bac bo H0 (Vi pham Markov bac 1)"
                if res["reject_h0"]
                else "Chap nhan H0 (Thoa man Markov bac 1)"
            ),
            "expected": exp["expected"],
            "elapsed_sec": float(res["elapsed_sec"]),
        }
        records.append(row)
        print("Result:", row)

    df = pd.DataFrame(records)
    csv_path = os.path.join(output_dir, "results_summary.csv")
    json_path = os.path.join(output_dir, "results_summary.json")
    fig_path = os.path.join(output_dir, "fig_kaggle_pvalues.png")
    zip_path = os.path.join(output_dir, "results_tv2.zip")

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {"fast_check": fast_check, "results": records},
            f,
            ensure_ascii=False,
            indent=2,
        )
    plot_pvalue_summary(df, fig_path)

    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in (csv_path, json_path, fig_path):
            zf.write(path, arcname=os.path.basename(path))

    print("Packaged all Kaggle results into:", zip_path)
    return df


def main() -> None:
    """Parse CLI arguments and launch the five-stage Kaggle suite."""
    parser = argparse.ArgumentParser(
        description="Run Member 2 MDN Markov order-1 experiments on Kaggle."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=resolve_default_data_dir(),
        help="Folder containing stage2/stage3/stage4 .npy datasets.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=".",
        help="Destination folder for summary CSV/JSON/PNG and results_tv2.zip.",
    )
    parser.add_argument(
        "--fast-check",
        action="store_true",
        help="Run quick smoke test (B=100, M=20, n_iter=200).",
    )
    args = parser.parse_args()
    run_all(args.data_dir, args.output_dir, fast_check=args.fast_check)


if __name__ == "__main__":
    main()
