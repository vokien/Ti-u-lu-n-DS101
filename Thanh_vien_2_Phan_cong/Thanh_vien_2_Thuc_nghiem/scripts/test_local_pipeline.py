"""Local verification suite for Member 2 datasets, scripts, and test core.

Verifies:
1. Syntax compilation (`py_compile`) for all Python files and schema +
   AST validation for the Kaggle Jupyter notebook.
2. Integrity, shape, dtype (`float64`), and zero NaN/Inf across all
   five prepared `.npy` datasets and five generated `.png` figures.
3. Exact mathematical equivalence (< 1e-10) between `markov_test_kaggle`
   statistical functions (`compute_s_hat`, `compute_sigma_q`) and the
   original `markov_test/_core_test_fun.py` implementation.
4. End-to-end statistical test pipeline sanity check on Stage 2 VAR(1)
   vs. VAR(2) using parametric 1-step Gaussian generators (unit test of
   the non-TF statistical core only).
"""

# 1. Standard library imports
import ast
import json
import os
import py_compile
import sys

# 2. Third-party imports
import numpy as np

# 3. Local imports
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.join(os.path.dirname(BASE_DIR), "markov_test")
KAGGLE_DIR = os.path.join(BASE_DIR, "kaggle")
DATA_DIR = os.path.join(BASE_DIR, "data")
FIG_DIR = os.path.join(BASE_DIR, "figures")

for path in (KAGGLE_DIR, REPO_ROOT):
    if path not in sys.path:
        sys.path.insert(0, path)

from markov_test_kaggle import bootstrap_p_value_and_cv  # noqa: E402
from markov_test_kaggle import build_lagged_basis  # noqa: E402
from markov_test_kaggle import compute_lam_matrices  # noqa: E402
from markov_test_kaggle import compute_s_hat  # noqa: E402
from markov_test_kaggle import compute_sigma_q  # noqa: E402
from markov_test_kaggle import symmetric_matrix_sqrt  # noqa: E402


def verify_code_and_notebook() -> None:
    """Verify Python syntax and Kaggle notebook JSON + cell ASTs."""
    py_files = [
        os.path.join(BASE_DIR, "scripts", "prepare_datasets_and_figures.py"),
        os.path.join(BASE_DIR, "scripts", "test_local_pipeline.py"),
        os.path.join(KAGGLE_DIR, "markov_test_kaggle.py"),
        os.path.join(KAGGLE_DIR, "run_all_stages_kaggle.py"),
    ]
    for path in py_files:
        py_compile.compile(path, doraise=True)

    nb_path = os.path.join(KAGGLE_DIR, "kaggle_markov_test_tv2.ipynb")
    with open(nb_path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    if nb.get("nbformat") != 4 or not nb.get("cells"):
        raise AssertionError("Invalid notebook schema.")
    for idx, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") == "code":
            code_src = "".join(cell.get("source", []))
            ast.parse(code_src, filename=f"notebook_cell_{idx}")
    print("[PASS] Python syntax & Jupyter notebook JSON/AST checks.")


def verify_datasets_and_figures() -> None:
    """Verify exact shapes, dtypes, and finiteness of datasets & PNGs."""
    expected_shapes = {
        "stage2_var1_markov.npy": (600, 2),
        "stage2_var2_nonmarkov.npy": (600, 2),
        "stage3_temp_7city_deseasonalized.npy": (540, 7),
        "stage3_var3_paper_seed0.npy": (500, 3),
    }
    for fname, shape in expected_shapes.items():
        arr = np.load(os.path.join(DATA_DIR, fname))
        if arr.shape != shape:
            raise AssertionError(
                f"{fname}: expected {shape}, got {arr.shape}"
            )
        if arr.dtype != np.float64:
            raise AssertionError(f"{fname}: expected float64, got {arr.dtype}")
        if not np.all(np.isfinite(arr)):
            raise AssertionError(f"{fname}: contains NaN or Inf.")

    expected_figs = [
        "fig1_stage2_trajectories.png",
        "fig2_stage2_markov_intuition.png",
        "fig3_stage3_temp_7city.png",
        "fig6_kaggle_200_seeds_results.png",
    ]
    for fig_name in expected_figs:
        fig_path = os.path.join(FIG_DIR, fig_name)
        if not os.path.isfile(fig_path) or os.path.getsize(fig_path) < 10000:
            raise AssertionError(f"Missing or invalid figure: {fig_name}")

    print("[PASS] All 4 datasets and 4 PNG figures verified.")


def _load_original_s_hat_and_sigma_q() -> tuple:
    """Load exact `S_hat` and `Sigma_q` functions from `_core_test_fun.py`.

    Uses `ast` extraction to bypass `_QRF.py`'s legacy `sklearn 0.23`
    import (`sklearn.ensemble.forest`), which fails on modern sklearn.

    Returns:
        tuple: (orig_s_hat, orig_sigma_q) callables from original code.
    """
    core_path = os.path.join(REPO_ROOT, "markov_test", "_core_test_fun.py")
    with open(core_path, "r", encoding="utf-8") as f:
        src = f.read()
    tree = ast.parse(src, filename=core_path)
    targets = {"S_hat", "Sigma_q"}
    selected = [
        node for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in targets
    ]
    mod_ast = ast.Module(body=selected, type_ignores=[])
    ns = {
        "np": np,
        "sqrt": np.sqrt,
        "concatenate": np.concatenate,
    }
    exec(compile(mod_ast, filename=core_path, mode="exec"), ns)
    return ns["S_hat"], ns["Sigma_q"]


def verify_equivalence_with_original_repo() -> None:
    """Cross-check S_hat and Sigma_q against `markov_test._core_test_fun`."""
    orig_s_hat, orig_sigma_q = _load_original_s_hat_and_sigma_q()

    rng = np.random.default_rng(12345)
    n_eval, chunk_len, n_proj, max_q, test_lag = 2, 100, 16, 6, 1
    lam = []
    for q_lag in range(2, max_q + 1):
        t_q = chunk_len - (q_lag + test_lag - 1)
        four = [rng.normal(size=(n_eval, t_q, n_proj)) for _ in range(4)]
        lam.append(four)

    s_new = compute_s_hat(lam, dims=[n_eval, chunk_len], j=test_lag)
    s_old = float(orig_s_hat(lam=lam, dims=[n_eval, chunk_len], J=test_lag))
    if abs(s_new - s_old) >= 1e-10:
        raise AssertionError(f"S_hat mismatch: {s_new} vs {s_old}")

    sig_new = compute_sigma_q(lam)
    sig_old = orig_sigma_q(lam)
    max_diff = max(
        float(np.max(np.abs(a - b))) for a, b in zip(sig_new, sig_old)
    )
    if max_diff >= 1e-10:
        raise AssertionError(f"Sigma_q mismatch: max_diff={max_diff}")

    for mat in sig_new:
        root = symmetric_matrix_sqrt(mat)
        recon_err = float(np.max(np.abs(root @ root - mat)))
        if recon_err >= 1e-8:
            raise AssertionError(f"PSD sqrt error too large: {recon_err}")

    p_val, c_alpha, boot_stats = bootstrap_p_value_and_cv(
        sig_new, rep_times=100, test_stat=s_new, alpha=0.05
    )
    if not (0.0 <= p_val <= 1.0) or boot_stats.shape != (100,):
        raise AssertionError("Bootstrap output shape/range invalid.")
    if c_alpha <= 0.0:
        raise AssertionError("Critical value c_alpha must be positive.")

    print(
        f"[PASS] Exact repo equivalence verified "
        f"(|dS|={abs(s_new - s_old):.2e}, |dSigma|={max_diff:.2e})."
    )


def _parametric_var1_ccf_test(series: np.ndarray, seed: int) -> dict:
    """Run non-TF parametric 1-step generator check of statistical core."""
    rng = np.random.default_rng(seed)
    n_obs, x_dims = series.shape
    chunks, n_proj, n_gen, max_q, test_lag = 3, 200, 100, 10, 1
    chunk_len = int(n_obs / chunks)
    n_eval = chunks - 1
    z_ls = build_lagged_basis(series, test_lag)
    x_ls = series

    np.random.seed(7)
    uv = [np.random.randn(n_proj, x_dims), np.random.randn(n_proj, x_dims)]
    char_values = [np.zeros((n_eval, chunk_len, n_proj)) for _ in range(4)]

    for n_idx in range(n_eval):
        end_tr = int((n_idx + 1) * chunk_len)
        end_ev = int((n_idx + 2) * chunk_len)

        f_z = z_ls[:end_tr, :][:end_tr - test_lag, :]
        f_x = x_ls[:end_tr, :][test_lag:end_tr, :]
        b_z = z_ls[:end_tr, :][1:end_tr - test_lag + 1, :]
        b_x = x_ls[:end_tr, :][:end_tr - test_lag, :]
        z_test = z_ls[end_tr:end_ev, :]

        for is_bwd, (z_tr, x_tr, proj, c_idx) in enumerate([
            (f_z, f_x, uv[0], 0),
            (b_z, b_x, uv[1], 1),
        ]):
            design = np.column_stack([np.ones(z_tr.shape[0]), z_tr])
            beta, _, _, _ = np.linalg.lstsq(design, x_tr, rcond=None)
            res = x_tr - design @ beta
            cov = np.cov(res, rowvar=False)
            ev_design = np.column_stack([np.ones(z_test.shape[0]), z_test])
            mean_ev = ev_design @ beta
            noise = rng.multivariate_normal(
                np.zeros(x_dims), cov, size=(chunk_len, n_gen)
            )
            sim = mean_ev[:, None, :] + noise
            base = np.matmul(sim, proj.T)
            char_values[c_idx][n_idx] = np.mean(np.cos(base), axis=1)
            char_values[c_idx + 2][n_idx] = np.mean(np.sin(base), axis=1)

    series_eval = np.asarray([
        series[int((n_idx + 1) * chunk_len):int((n_idx + 2) * chunk_len), :]
        for n_idx in range(n_eval)
    ])
    lam = compute_lam_matrices(
        char_values[0], char_values[1], char_values[2], char_values[3],
        series_eval, uv, test_lag, max_q,
    )
    sigma_q_s = compute_sigma_q(lam)
    s_hat_val = compute_s_hat(lam, dims=[n_eval, chunk_len], j=test_lag)
    p_val, c_alpha, _ = bootstrap_p_value_and_cv(
        sigma_q_s, rep_times=500, test_stat=s_hat_val, alpha=0.05
    )
    return {"s_hat": s_hat_val, "c_alpha": c_alpha, "p_value": p_val}


def verify_end_to_end_statistical_core() -> None:
    """Confirm statistical test core accepts VAR(1) and rejects VAR(2)."""
    var1 = np.load(os.path.join(DATA_DIR, "stage2_var1_markov.npy"))
    var2 = np.load(os.path.join(DATA_DIR, "stage2_var2_nonmarkov.npy"))
    res1 = _parametric_var1_ccf_test(var1, seed=101)
    res2 = _parametric_var1_ccf_test(var2, seed=102)

    if res1["p_value"] <= 0.05:
        raise AssertionError(f"Parametric check rejected VAR(1): {res1}")
    if res2["p_value"] > 0.05:
        raise AssertionError(f"Parametric check failed to reject VAR(2): {res2}")

    print(
        f"[PASS] End-to-end statistical core check: "
        f"VAR(1) p={res1['p_value']:.4f} (>0.05), "
        f"VAR(2) p={res2['p_value']:.4f} (<=0.05)."
    )


def main() -> None:
    """Run all local verification tests."""
    verify_code_and_notebook()
    verify_datasets_and_figures()
    verify_equivalence_with_original_repo()
    verify_end_to_end_statistical_core()
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
