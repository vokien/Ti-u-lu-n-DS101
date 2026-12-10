"""Self-contained TF 2.x/NumPy Markov property test module for Kaggle.

Reimplements the MDN-based conditional forward-backward Markov test from
Zhou et al. (2023) (`REAL.py`, `MDN_VAR_CV.py`, `_core_test_fun.py`)
with pure TensorFlow variables and @tf.function graph acceleration,
removing fragile `tensorflow_probability` and Keras version ties while
preserving the exact statistical estimator and bootstrap logic.
"""

# 1. Standard library imports
from dataclasses import dataclass
from dataclasses import field
import math
import random
import time

# 2. Third-party imports
import numpy as np
from scipy.linalg import eigh


@dataclass
class MarkovTestConfig:
    """Hyperparameters matching `Setting` in `markov_test` scripts."""

    n_obs: int
    x_dims: int
    test_lag: int = 1
    chunks: int = 3
    n_proj: int = 1000
    n_gen: int = 100
    max_lag_q: int = 10
    lr: float = 0.005
    num_h: int = 40
    n_iter: int = 6000
    cv_numk: list = field(default_factory=lambda: [1, 3, 5, 7])
    k_forward: int = 1
    k_backward: int = 1
    bootstrap_reps: int = 1000
    alpha: float = 0.05
    verbose: bool = False


def build_lagged_basis(series: np.ndarray, test_lag: int) -> np.ndarray:
    """Build lagged state matrix Z_ls matching `REAL.py` indexing.

    Args:
        series (np.ndarray): Multivariate series of shape (T, d).
        test_lag (int): Candidate Markov order k >= 1.

    Returns:
        np.ndarray: Lagged covariate matrix of shape (T, k * d).
    """
    n_obs = series.shape[0]
    series_rep = np.concatenate((series, series), axis=0)
    rows = [
        series_rep[k:(k + test_lag), :].reshape(-1)
        for k in range(n_obs)
    ]
    return np.asarray(rows, dtype=np.float64)


def compute_lam_matrices(
        phi_r: np.ndarray,
        psi_r: np.ndarray,
        phi_i: np.ndarray,
        psi_i: np.ndarray,
        series_eval: np.ndarray,
        uv: list,
        test_lag: int,
        max_lag_q: int) -> list:
    """Compute doubly robust residual products across lags q = 2..Q.

    Args:
        phi_r (np.ndarray): Real forward CCF, shape (N, K, B).
        psi_r (np.ndarray): Real backward CCF, shape (N, K, B).
        phi_i (np.ndarray): Imag forward CCF, shape (N, K, B).
        psi_i (np.ndarray): Imag backward CCF, shape (N, K, B).
        series_eval (np.ndarray): Evaluation chunks, shape (N, K, d).
        uv (list): Two random projection matrices of shape (B, d).
        test_lag (int): Markov order under test (k >= 1).
        max_lag_q (int): Largest lag Q in test statistic.

    Returns:
        list: Length (Q - 1) list of [lam_rr, lam_ii, lam_ir, lam_ri].
    """
    temp_f = series_eval.dot(uv[0].T)
    temp_b = series_eval.dot(uv[1].T)
    c_x, s_x = np.cos(temp_f), np.sin(temp_f)
    c_xa, s_xa = np.cos(temp_b), np.sin(temp_b)

    left_cos_r = c_x - np.roll(phi_r, test_lag, axis=1)
    left_sin_i = s_x - np.roll(phi_i, test_lag, axis=1)
    right_cos_r = c_xa - np.roll(psi_r, -1, axis=1)
    right_sin_i = s_xa - np.roll(psi_i, -1, axis=1)

    lam = []
    for q_lag in range(2, max_lag_q + 1):
        shift = q_lag + test_lag - 1
        start_t = q_lag + test_lag - 1
        rc_shift = np.roll(right_cos_r, shift, axis=1)
        rs_shift = np.roll(right_sin_i, shift, axis=1)
        lam_rr = np.multiply(left_cos_r, rc_shift)[:, start_t:, :]
        lam_ii = np.multiply(left_sin_i, rs_shift)[:, start_t:, :]
        lam_ir = np.multiply(left_sin_i, rc_shift)[:, start_t:, :]
        lam_ri = np.multiply(left_cos_r, rs_shift)[:, start_t:, :]
        lam.append([lam_rr, lam_ii, lam_ir, lam_ri])
    return lam


def compute_s_hat(lam: list, dims: list, j: int = 1) -> float:
    """Compute max-type doubly robust test statistic matching `_core_test_fun`.

    Args:
        lam (list): List from `compute_lam_matrices`.
        dims (list): Two integers [N, K] (eval chunks and chunk size).
        j (int): Markov order `test_lag` under test.

    Returns:
        float: Composite test statistic S_hat.
    """
    gamma = [
        np.array([np.mean(block[i], axis=(0, 1)) for block in lam])
        for i in range(4)
    ]
    gamma_r = gamma[0] - gamma[1]
    gamma_i = gamma[2] + gamma[3]

    n_chunks, chunk_len = dims
    max_lag_q = gamma_r.shape[0] + 1
    stats_per_q = []
    for q_lag in range(2, max_lag_q + 1):
        scale = np.sqrt(n_chunks * (chunk_len + 1 - q_lag - j))
        val = max(
            float(np.max(gamma_r[q_lag - 2, :])),
            float(np.max(gamma_i[q_lag - 2, :])),
        )
        stats_per_q.append(scale * val)
    return float(max(stats_per_q))


def compute_sigma_q(q_four_lams: list) -> list:
    """Estimate lag-specific covariance matrices matching `_core_test_fun`.

    Args:
        q_four_lams (list): List of [lam_rr, lam_ii, lam_ir, lam_ri].

    Returns:
        list: Symmetric PSD covariance matrices of shape (2B, 2B).
    """
    sigma_q_list = []
    for four_lams in q_four_lams:
        lam_rr, lam_ii, lam_ir, lam_ri = four_lams
        lam = np.concatenate([lam_rr - lam_ii, lam_ri + lam_ir], axis=2)
        n_chunks, t_q, bb = lam.shape
        sigma_q = np.zeros((bb, bb), dtype=np.float64)
        for idx in range(n_chunks):
            sigma_q += lam[idx].T.dot(lam[idx])
        sigma_q_list.append(sigma_q / (n_chunks * t_q))
    return sigma_q_list


def symmetric_matrix_sqrt(mat: np.ndarray) -> np.ndarray:
    """Compute exact real PSD square root via eigendecomposition.

    Args:
        mat (np.ndarray): Symmetric positive semi-definite matrix.

    Returns:
        np.ndarray: Matrix square root S such that S @ S ~ mat.
    """
    sym = 0.5 * (mat + mat.T)
    eigvals, eigvecs = eigh(sym)
    clipped = np.maximum(eigvals, 0.0)
    return (eigvecs * np.sqrt(clipped)) @ eigvecs.T


def bootstrap_p_value_and_cv(
        q_sigma_q: list,
        rep_times: int = 1000,
        test_stat: float = 0.0,
        alpha: float = 0.05) -> tuple:
    """Run high-dimensional multiplier bootstrap for p-value & c_alpha.

    Args:
        q_sigma_q (list): Covariance matrices from `compute_sigma_q`.
        rep_times (int): Number of Monte Carlo bootstrap draws.
        test_stat (float): Observed test statistic S_hat.
        alpha (float): Significance level for critical value c_alpha.

    Returns:
        tuple: (p_value, c_alpha, boot_stats_array).
    """
    bb = q_sigma_q[0].shape[0]
    q_count = len(q_sigma_q)
    sigma_squares = [symmetric_matrix_sqrt(mat) for mat in q_sigma_q]

    boot_stats = np.empty(rep_times, dtype=np.float64)
    for seed in range(rep_times):
        np.random.seed(seed)
        z_mat = np.random.randn(bb, q_count)
        q_maxes = [
            float(np.max(sigma_squares[q_idx].dot(z_mat[:, q_idx])))
            for q_idx in range(q_count)
        ]
        boot_stats[seed] = max(q_maxes)

    prop_below = np.sum(np.abs(test_stat) > np.abs(boot_stats)) / rep_times
    p_val = round(float(1.0 - prop_below), 4)
    c_alpha = float(np.quantile(np.abs(boot_stats), 1.0 - alpha))
    return p_val, c_alpha, boot_stats


def _train_mdn_1d_model(
        z_train: np.ndarray,
        x_train: np.ndarray,
        hidden_units: int,
        k_mixt: int,
        num_iter: int,
        lr: float,
        seed_utils: int) -> tuple:
    """Train 1D Gaussian-mixture MDN parameters with pure TF variables.

    Args:
        z_train (np.ndarray): Training covariates, shape (N_tr, in_dim).
        x_train (np.ndarray): Scalar target values, shape (N_tr, 1).
        hidden_units (int): Number of ReLU nodes in the hidden layer.
        k_mixt (int): Number of Gaussian mixture components G.
        num_iter (int): Number of Adam optimization iterations.
        lr (float): Adam learning rate.
        seed_utils (int): Random seed (falls back on NaN down to 2018).

    Returns:
        tuple: (forward_fn, used_seed, tf_module) if converged.
    """
    import tensorflow as tf

    if seed_utils < 2018:
        raise RuntimeError("MDN training diverged to NaN across seeds.")

    tf.keras.backend.set_floatx("float64")
    np.random.seed(seed_utils)
    random.seed(seed_utils)
    tf.random.set_seed(seed_utils)

    in_dim = z_train.shape[1]
    z_tr_tf = tf.constant(z_train, dtype=tf.float64)
    x_tr_tf = tf.constant(x_train.reshape(-1, 1), dtype=tf.float64)

    init_h = tf.keras.initializers.GlorotUniform(seed=seed_utils)
    init_a = tf.keras.initializers.GlorotUniform(seed=seed_utils + 1)
    init_m = tf.keras.initializers.GlorotUniform(seed=seed_utils + 2)
    init_s = tf.keras.initializers.GlorotUniform(seed=seed_utils + 3)

    w_h = tf.Variable(init_h((in_dim, hidden_units), dtype=tf.float64))
    b_h = tf.Variable(tf.zeros((hidden_units,), dtype=tf.float64))
    w_a = tf.Variable(init_a((hidden_units, k_mixt), dtype=tf.float64))
    b_a = tf.Variable(tf.zeros((k_mixt,), dtype=tf.float64))
    w_m = tf.Variable(init_m((hidden_units, k_mixt), dtype=tf.float64))
    b_m = tf.Variable(tf.zeros((k_mixt,), dtype=tf.float64))
    w_s = tf.Variable(init_s((hidden_units, k_mixt), dtype=tf.float64))
    b_s = tf.Variable(tf.zeros((k_mixt,), dtype=tf.float64))

    tvars = [w_h, b_h, w_a, b_a, w_m, b_m, w_s, b_s]
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    log_2pi = tf.constant(math.log(2.0 * math.pi), dtype=tf.float64)

    def forward_params(inputs: tf.Tensor) -> tuple:
        hidden = tf.nn.relu(tf.matmul(inputs, w_h) + b_h)
        alpha = tf.nn.softmax(tf.matmul(hidden, w_a) + b_a)
        mu = tf.matmul(hidden, w_m) + b_m
        raw_sigma = tf.nn.softplus(tf.matmul(hidden, w_s) + b_s)
        sigma = tf.maximum(raw_sigma, 1e-6)
        return alpha, mu, sigma

    @tf.function
    def train_step() -> tf.Tensor:
        with tf.GradientTape() as tape:
            alpha, mu, sigma = forward_params(z_tr_tf)
            log_w = tf.math.log(tf.maximum(alpha, 1e-30))
            z_score = (x_tr_tf - mu) / sigma
            log_norm = (
                -0.5 * log_2pi
                - tf.math.log(sigma)
                - 0.5 * (z_score ** 2)
            )
            log_mix = tf.math.reduce_logsumexp(log_w + log_norm, axis=1)
            loss = -tf.reduce_sum(log_mix)
        grads = tape.gradient(loss, tvars)
        grads, _ = tf.clip_by_global_norm(grads, clip_norm=1.0)
        optimizer.apply_gradients(zip(grads, tvars))
        return loss

    for _ in range(num_iter):
        loss_val = train_step()
        if not np.isfinite(float(loss_val.numpy())):
            return _train_mdn_1d_model(
                z_train, x_train, hidden_units, k_mixt,
                num_iter, lr, seed_utils - 1,
            )

    return forward_params, seed_utils, tf


def _fit_and_sample_mdn_1d(
        z_train: np.ndarray,
        x_train: np.ndarray,
        z_eval: np.ndarray,
        hidden_units: int,
        k_mixt: int,
        n_gen: int,
        num_iter: int,
        lr: float,
        seed_utils: int = 2021) -> np.ndarray:
    """Fit a 1D MDN and draw M samples per evaluation row.

    Args:
        z_train (np.ndarray): Covariates of shape (N_tr, in_dim).
        x_train (np.ndarray): Target column of shape (N_tr, 1).
        z_eval (np.ndarray): Conditioning inputs of shape (N_ev, in_dim).
        hidden_units (int): Number of ReLU hidden nodes.
        k_mixt (int): Number of Gaussian mixture components G.
        n_gen (int): Number of Monte Carlo draws M per row of z_eval.
        num_iter (int): Adam training steps.
        lr (float): Adam learning rate.
        seed_utils (int): Initial seed with NaN retry fallback.

    Returns:
        np.ndarray: Sampled observations of shape (n_gen, N_ev).
    """
    forward_params, used_seed, tf = _train_mdn_1d_model(
        z_train, x_train, hidden_units, k_mixt, num_iter, lr, seed_utils
    )
    z_ev_tf = tf.constant(z_eval, dtype=tf.float64)
    alpha_ev, mu_ev, sigma_ev = forward_params(z_ev_tf)
    logits = tf.math.log(tf.maximum(alpha_ev, 1e-30))
    comp_idx = tf.random.categorical(
        logits, num_samples=n_gen, seed=used_seed
    )
    mu_sel = tf.gather(mu_ev, comp_idx, batch_dims=1)
    sigma_sel = tf.gather(sigma_ev, comp_idx, batch_dims=1)
    eps = tf.random.normal(
        tf.shape(mu_sel), dtype=tf.float64, seed=used_seed + 10
    )
    samples_ev_by_m = mu_sel + sigma_sel * eps
    return tf.transpose(samples_ev_by_m).numpy()


def _fit_and_sample_mdn_chain(
        z_train: np.ndarray,
        x_train: np.ndarray,
        z_test0: np.ndarray,
        x_sim_prev: list,
        hidden_units: int,
        k_mixt: int,
        n_gen: int,
        num_iter: int,
        lr: float,
        seed_utils: int = 2021) -> np.ndarray:
    """Fit conditional MDN for dimension j > 1 and draw matched samples.

    Args:
        z_train (np.ndarray): Conditioning covariates including dims < j.
        x_train (np.ndarray): Target dimension column, shape (N_tr, 1).
        z_test0 (np.ndarray): Base evaluation covariates, shape (K, in_0).
        x_sim_prev (list): Length-K list of arrays with shape (M, j - 1).
        hidden_units (int): Hidden layer width.
        k_mixt (int): Gaussian mixture count G.
        n_gen (int): Number of generated samples M.
        num_iter (int): Adam training steps.
        lr (float): Learning rate.
        seed_utils (int): Initial seed with NaN retry fallback.

    Returns:
        np.ndarray: Sampled values of shape (n_gen, K).
    """
    forward_params, _, tf = _train_mdn_1d_model(
        z_train, x_train, hidden_units, k_mixt, num_iter, lr, seed_utils
    )
    z_eval_blocks = [
        np.concatenate(
            [np.tile(z_test0[[k], :], (n_gen, 1)), x_sim_prev[k]], axis=1
        )
        for k in range(z_test0.shape[0])
    ]
    z_eval_tf = tf.constant(np.vstack(z_eval_blocks), dtype=tf.float64)
    alpha_ev, mu_ev, sigma_ev = forward_params(z_eval_tf)
    logits = tf.math.log(tf.maximum(alpha_ev, 1e-30))
    comp_idx = tf.random.categorical(logits, num_samples=1, seed=2021)
    mu_sel = tf.gather(mu_ev, comp_idx, batch_dims=1)[:, 0]
    sigma_sel = tf.gather(sigma_ev, comp_idx, batch_dims=1)[:, 0]
    eps = tf.random.normal(tf.shape(mu_sel), dtype=tf.float64, seed=2022)
    flat_draw = mu_sel + sigma_sel * eps
    reshaped = tf.reshape(flat_draw, (z_test0.shape[0], n_gen))
    return tf.transpose(reshaped).numpy()


def _sample_multivariate_mdn(
        z_train: np.ndarray,
        x_train: np.ndarray,
        z_test: np.ndarray,
        hidden_units: int,
        k_mixt: int,
        n_gen: int,
        num_iter: int,
        lr: float) -> np.ndarray:
    """Factorized multivariate MDN sampling via chain rule across d dims.

    Args:
        z_train (np.ndarray): Covariate matrix, shape (N_tr, in_dim).
        x_train (np.ndarray): Multivariate response, shape (N_tr, d).
        z_test (np.ndarray): Test conditioning rows, shape (K, in_dim).
        hidden_units (int): Hidden layer width.
        k_mixt (int): Gaussian mixture components G.
        n_gen (int): Number of generated copies M.
        num_iter (int): Training iterations.
        lr (float): Learning rate.

    Returns:
        np.ndarray: Generated tensor of shape (K, M, d).
    """
    x_dims = x_train.shape[1]
    sample_dim1 = _fit_and_sample_mdn_1d(
        z_train, x_train[:, [0]], z_test,
        hidden_units, k_mixt, n_gen, num_iter, lr,
    )
    x_fake_old = [
        sample_dim1[:, k].reshape(-1, 1) for k in range(z_test.shape[0])
    ]
    x_fake_new = x_fake_old

    for note in range(1, x_dims):
        z_cond = np.concatenate((z_train, x_train[:, :note]), axis=1)
        sample_next = _fit_and_sample_mdn_chain(
            z_cond, x_train[:, [note]], z_test, x_fake_old,
            hidden_units, k_mixt, n_gen, num_iter, lr,
        )
        x_fake_add = [
            sample_next[:, k].reshape(-1, 1) for k in range(z_test.shape[0])
        ]
        x_fake_new = [
            np.concatenate([x_fake_old[k], x_fake_add[k]], axis=1)
            for k in range(len(x_fake_old))
        ]
        x_fake_old = x_fake_new

    return np.asarray(x_fake_new, dtype=np.float64)


def run_real_cv(config: MarkovTestConfig, series: np.ndarray) -> tuple:
    """Select forward and backward mixture counts G via CV as in `REAL.py`.

    Args:
        config (MarkovTestConfig): Experiment configuration object.
        series (np.ndarray): Input 2D series of shape (T, d).

    Returns:
        tuple: (best_k_forward, best_k_backward).
    """
    n_obs = config.n_obs
    test_lag = config.test_lag
    chunk_len = int(n_obs / config.chunks)
    z_ls = build_lagged_basis(series, test_lag)
    x_ls = series

    f_z = z_ls[:chunk_len, :][:int(chunk_len - test_lag), :]
    f_x = x_ls[:chunk_len, :][test_lag:chunk_len, :]
    b_z = z_ls[:chunk_len, :][1:int(chunk_len - test_lag + 1), :]
    b_x = x_ls[:chunk_len, :][:int(chunk_len - test_lag), :]

    f_half = f_z.shape[0] // 2
    b_half = b_z.shape[0] // 2

    cv_err_f, cv_err_b = [], []
    for numk in config.cv_numk:
        sim_f = _sample_multivariate_mdn(
            f_z[:f_half, :], f_x[:f_half, :], f_z[f_half:, :],
            config.num_h, numk, config.n_gen, config.n_iter, config.lr,
        )
        sim_b = _sample_multivariate_mdn(
            b_z[:b_half, :], b_x[:b_half, :], b_z[b_half:, :],
            config.num_h, numk, config.n_gen, config.n_iter, config.lr,
        )
        cv_err_f.append(
            float(np.mean((np.mean(sim_f, axis=1) - f_x[f_half:, :]) ** 2))
        )
        cv_err_b.append(
            float(np.mean((np.mean(sim_b, axis=1) - b_x[b_half:, :]) ** 2))
        )

    k_fwd = int(config.cv_numk[int(np.argmin(cv_err_f))])
    k_bwd = int(config.cv_numk[int(np.argmin(cv_err_b))])
    return k_fwd, k_bwd


def run_real_test(config: MarkovTestConfig, series: np.ndarray) -> dict:
    """Execute full doubly robust MDN Markov test and return metrics.

    Args:
        config (MarkovTestConfig): Configuration with chosen G counts.
        series (np.ndarray): Multivariate series of shape (T, d).

    Returns:
        dict: Keys `p_value`, `s_hat`, `c_alpha`, `k_forward`,
            `k_backward`, `elapsed_sec`, `reject_h0`.
    """
    t0 = time.time()
    n_obs = config.n_obs
    x_dims = config.x_dims
    test_lag = config.test_lag
    chunk_len = int(n_obs / config.chunks)
    n_eval = config.chunks - 1
    z_ls = build_lagged_basis(series, test_lag)
    x_ls = series

    np.random.seed(7)
    uv = [
        np.random.randn(config.n_proj, x_dims),
        np.random.randn(config.n_proj, x_dims),
    ]
    char_values = [
        np.zeros((n_eval, chunk_len, config.n_proj), dtype=np.float64)
        for _ in range(4)
    ]

    for n_idx in range(n_eval):
        end_tr = int((n_idx + 1) * chunk_len)
        end_ev = int((n_idx + 2) * chunk_len)

        f_z = z_ls[:end_tr, :][:int(end_tr - test_lag), :]
        f_x = x_ls[:end_tr, :][test_lag:end_tr, :]
        b_z = z_ls[:end_tr, :][1:int(end_tr - test_lag + 1), :]
        b_x = x_ls[:end_tr, :][:int(end_tr - test_lag), :]
        z_test = z_ls[end_tr:end_ev, :]

        sim_f = _sample_multivariate_mdn(
            f_z, f_x, z_test, config.num_h, config.k_forward,
            config.n_gen, config.n_iter, config.lr,
        )
        sim_b = _sample_multivariate_mdn(
            b_z, b_x, z_test, config.num_h, config.k_backward,
            config.n_gen, config.n_iter, config.lr,
        )

        base_f = np.matmul(sim_f, uv[0].T)
        char_values[0][n_idx] = np.mean(np.cos(base_f), axis=1)
        char_values[2][n_idx] = np.mean(np.sin(base_f), axis=1)

        base_b = np.matmul(sim_b, uv[1].T)
        char_values[1][n_idx] = np.mean(np.cos(base_b), axis=1)
        char_values[3][n_idx] = np.mean(np.sin(base_b), axis=1)

    series_eval = np.asarray(
        [
            series[int((n_idx + 1) * chunk_len):int((n_idx + 2) * chunk_len), :]
            for n_idx in range(n_eval)
        ],
        dtype=np.float64,
    )
    lam = compute_lam_matrices(
        char_values[0], char_values[1], char_values[2], char_values[3],
        series_eval, uv, test_lag, config.max_lag_q,
    )
    sigma_q_s = compute_sigma_q(lam)
    s_hat_val = compute_s_hat(lam, dims=[n_eval, chunk_len], j=test_lag)
    p_val, c_alpha, _ = bootstrap_p_value_and_cv(
        sigma_q_s,
        rep_times=config.bootstrap_reps,
        test_stat=s_hat_val,
        alpha=config.alpha,
    )
    elapsed = time.time() - t0
    return {
        "p_value": p_val,
        "s_hat": s_hat_val,
        "c_alpha": c_alpha,
        "k_forward": config.k_forward,
        "k_backward": config.k_backward,
        "elapsed_sec": round(elapsed, 2),
        "reject_h0": bool(p_val <= config.alpha),
    }
