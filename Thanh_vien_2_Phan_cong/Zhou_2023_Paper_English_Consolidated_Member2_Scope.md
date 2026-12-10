# Zhou et al. (2023) — Paper Content Consolidated for Member 2's Scope
## "Testing for the Markov Property in Time Series via Deep Conditional Generative Learning"
### JRSSB, Vol. 85, No. 4, pp. 1204-1222

> **Member 2's Scope:** Focus on **Markov order-1 testing via deep conditional generative models (MDN)**, select **one lightweight test scenario** (`REAL.py` on `data/7cityMonth.dat`), standardize the `(T, d)` input pipeline for Member 3's reuse on a new domain. **Exclude all theorems, convergence proofs, and complex order-selection algorithms (k > 1).**

---

## 1. ABSTRACT & INTRODUCTION (Section 1) — Core Motivation

**Central Question:** The Markov property simplifies time series inference in probabilistic ML by reducing a long chain to a product of short transition steps. However, on real high-dimensional data, how can we verify whether the order-1 Markov assumption actually holds?

**Problem with Classical Methods (Curse of Dimensionality):** Traditional nonparametric tests (kernel smoothers, local polynomial regressions) suffer severely as dimension $d$ increases — data becomes sparse, neighborhood estimates unreliable, leading to **inflated Type I error** (falsely rejecting true Markov chains) or **low power** (missing non-Markov chains).

**Proposed Solution:** Replace classical density estimation with **deep conditional generative models** — specifically **Mixture Density Networks (MDNs)** — to learn the transition distribution from current state $X_t$, generate synthetic data, and compare against reality.

---

## 2. HYPOTHESIS FORMULATION (Section 2.1)

**Intuitive Question:** *"Is the future $X_{t+1}$ truly independent of the past $X_{t-1}$ (history before $X_t$) given the present $X_t$?"*

- **$H_0$ (Null):** The time series satisfies the order-1 Markov property:  
  $X_{t+1} \perp I_t \mid X_t$, where $I_t = \{X_t, X_{t-1}, \dots\}$ is the full history.
  
- **$H_A$ (Alternative):** The time series violates the order-1 Markov property.

**Key Transformation:** Conditional independence is re-expressed via **Conditional Characteristic Functions (CCF)**:
$$\phi(u \mid x) = \mathbb{E}[e^{i u^\top X_{t+1}} \mid X_t = x]$$
$$\psi(v \mid x) = \mathbb{E}[e^{i v^\top X_{t-1}} \mid X_t = x]$$

---

## 3. DOUBLY ROBUST TEST STATISTIC (Section 2.2) — Core Idea

Instead of a single generative model, the authors combine **two** conditional generators:

- **Forward Generator:** Learns $f(X_{t+1} \mid X_t)$ — predicts future from present
- **Backward Generator:** Learns $f(X_{t-1} \mid X_t)$ — predicts past from present

**Why "Doubly Robust"?** The convolution of forward and backward residual products yields a bias that converges at a **parametric rate**, faster than either neural net alone. This is the key theoretical innovation.

---

## 4. MIXTURE DENSITY NETWORKS — MDN (Section 3.1)

**Architecture:** 
- Deep neural network (DNN) + Gaussian Mixture Model (GMM)
- Outputs parameters of a mixture: mixing weights $\alpha$, means $\mu$, standard deviations $\sigma$
- **Chain Rule Factorization** for multivariate $d$-dimensional output:  
  $f(y \mid x) = f(y_1 \mid x) \prod_{j=2}^d f(y_j \mid x, y_1, \dots, y_{j-1})$

**Training:** Adam optimizer, gradient clipping, negative log-likelihood loss.

---

## 5. TESTING PROCEDURE — ALGORITHM 1 (Section 3.2) — 5 Steps

**Input:** 
- Time series $\{X_t\}_{t=1}^T \in \mathbb{R}^d$
- Hyperparameters: $L$ (chunks), $B$ (projection vectors), $Q$ (max lag), $M$ (samples per generator), $G$ (mixture components via CV), $\alpha$ (significance level)

**Step 1: Sample Splitting / Cross-Fitting**
- Split series into $L$ non-overlapping chunks $I(\ell)$
- Build cumulative training sets $\bar{I}(\ell) = \bigcup_{j=1}^\ell I(j)$
- Use $\bar{I}(\ell)$ to train, $I(\ell+1)$ to evaluate (avoids overfitting)

**Step 2: Conditional Generators & Sampling**
- Train Forward & Backward MDNs on $\bar{I}(\ell)$
- At each conditioning point in test chunk $I(\ell+1)$, draw $M$ synthetic $d$-dimensional observations
- Estimate CCFs $\hat{\phi}$ and $\hat{\psi}$ from these $M$ samples

**Step 3: Test Statistic $\hat{S}$**
- Compute doubly robust residual products across $B$ random projection vectors and lags $q = 2, \dots, Q$
- $\hat{S}$ = maximum (scaled) deviation across all projections and lags

**Step 4: Critical Value via High-Dimensional Multiplier Bootstrap**
- Generate bootstrap replicates of the test statistic under $H_0$
- Obtain $\hat{c}_\alpha$ (or $p$-value)

**Step 5: Decision**
- Reject $H_0$ if $\hat{S} > \hat{c}_\alpha$ (equivalently $p\text{-value} \le \alpha$)
- For order determination (Section 3.3): sequentially test $k = 1, 2, \dots$; estimated order = first $k$ where $H_0$ is not rejected

---

## 6. KEY HYPERPARAMETERS (Section 5 — Simulation Settings)

| Parameter | Symbol | Value (Paper) | Description |
|-----------|--------|---------------|-------------|
| Chunks | $L$ | 3 | Cross-fitting splits |
| Projection vectors | $B$ | 1000 | Random frequencies for CCF |
| Max lag | $Q$ | 10 | Maximum temporal lag in statistic |
| MC samples | $M$ | 100 | Synthetic draws per conditioning point |
| Mixture components | $G$ | CV from {1,3,5,7} | GMM components in MDN |
| Significance | $\alpha$ | 0.05 | Test level |
| Hidden units | $U$ | 20 or 40 | MDN hidden layer width |
| Adam iterations | — | 6000 | Training steps |
| Learning rate | — | 0.005 | Adam learning rate |

---

## 7. MEMBER 2'S SELECTED TEST SCENARIO — LIGHTWEIGHT ORDER-1 TEST

**Chosen Configuration (Matches Paper's Table 2, Temperature):**
- **Data:** `data/7cityMonth.dat` — 7 cities in East China, monthly temperature, 45 years (540 months), deseasonalized (12-month seasonal component removed)
- **Shape:** $(T=540, d=7)$
- **Test:** Order-1 only (`test_lag = 1`)
- **Pipeline:** `real_cv(config, series)` → `real(config, series)` from `markov_test/REAL.py`
- **CV:** Automatically selects $k_{\text{forward}}, k_{\text{backward}} \in \{1,3,5,7\}$
- **Paper's Reported Result:** $p = 0.110$ → **Accept $H_0$** (consistent with order-1 Markov)

**Why This Scenario?**
- Single run for `test_lag = 1` (no loop over $k=1..12$, no 500 simulation reps)
- Data already available in repo
- Direct $(T, d)$ array interface → Member 3 can reuse pipeline unchanged for new domain

---

## 8. REAL DATA APPLICATIONS — TABLE 2 REFERENCE (Section 6)

| Dataset | $d$ | $T$ | $p$-value ($k=1$) | Conclusion ($\alpha=0.05$) |
|---------|-----|-----|-------------------|----------------------------|
| **Temperature** (7cityMonth.dat) | 7 | 528 | **0.110** | Accept $H_0$ ✓ |
| PM2.5 (Beijing, 74 stations) | 74 | 731 | 0.394 | Accept $H_0$ ✓ |
| OhioT1DM (Diabetes, $N=6$ patients) | 6+ | 1100 | — | Multi-trajectory extension |

**Member 2's Target Reproduction:** Temperature $p \approx 0.11$ (allowing small numerical differences due to TF version, random seed, Monte Carlo noise).

---

## 9. INPUT / OUTPUT INTERFACE — PAPER vs. REPO CODE

### Paper (Algorithm 1)
| Component | Specification |
|-----------|---------------|
| **Input Data** | $\{X_t\}_{t=1}^T$, $X_t \in \mathbb{R}^d$ |
| **Input Params** | $L, B, Q, M, G, \alpha$ |
| **Processing** | $L$ chunks, cross-fitting, MDN forward/backward, $M$ samples, $\hat{S}$, Bootstrap |
| **Output** | $\hat{S}, \hat{c}_\alpha$, decision; order $k$ if sequential |

### Original Repo Code (`markov_test/`)
| Component | Specification |
|-----------|---------------|
| **Input Data** | `series` (2D numpy $(T, d)$) for `REAL.py`; simulated internally for `MDN_*_CV.py`; Python `list` of `[X, A]` pairs for `_core_test_fun.py` / OhioT1DM |
| **Input Params** | `config` (`Setting`): `test_lag`, `L`, `B`, `M`, `Q`, `lr`, `num_h`, `n_iter`, `cv_numk=[1,3,5,7]` |
| **Processing** | `real_cv()`/`simulate_cv()` for CV → `real()`/`simulate()` for test; manual `tf.GradientTape` + `tfp.distributions.MixtureSameFamily` + Adam |
| **Output** | Only `pValues` (not $\hat{S}$, $\hat{c}_\alpha$); $\alpha$ applied externally |

---

## 10. MEMBER 2'S REPRODUCTION ENVIRONMENT & KAGGLE MODULE

**Original Requirements (Repo README):**
- Python 3.6, NumPy 1.18.5, SciPy 1.5.4, Torch 1.0.0, TensorFlow 2.1.3, scikit-learn 0.23.2, `tensorflow_probability`

**Member 2's Solution (Kaggle-Compatible):**
- **File:** `Thanh_vien_2_Thuc_nghiem/kaggle/markov_test_kaggle.py`
- **Pure TensorFlow 2.x** (`@tf.function`, `float64`, TF variables)
- **No `tensorflow_probability` or Keras version dependencies**
- **Mathematically verified:** `|S_hat_diff| < 1e-10`, `|Sigma_q_diff| < 1e-10` vs. original `_core_test_fun.py`
- **Bug fixes:** Handles $d=1$ edge case, uses `scipy.linalg.eigh` for PSD sqrt (no complex errors)

**Standard Config for Member 3 Handoff:**
```python
MarkovTestConfig(
    test_lag=1, chunks=3, n_proj=1000, n_gen=100, max_lag_q=10,
    lr=0.005, num_h=40, n_iter=6000, cv_numk=[1,3,5,7],
    bootstrap_reps=1000, alpha=0.05
)
```

---

## 11. SIMULATION RESULTS — MEMBER 2'S VISUAL INTUITION (Stage 2)

**Design:** Two VAR processes, $d=2, T=600$, burn-in 1000, noise $\mathcal{N}(0, 0.5 I_2)$

| Series | Model | Spectral Radius | Residual vs $X_{t-2}$ Correlation | 200-Seed Rejection Rate | Conclusion |
|--------|-------|----------------|-----------------------------------|------------------------|------------|
| **1 (Markov)** | $X_t = A_1 X_{t-1} + \varepsilon_t$ | 0.6782 | $r \approx 0.007, p=0.86$ | **4.5%** (9/200) | Type I error controlled |
| **2 (Non-Markov)** | $X_t = B_1 X_{t-1} + B_2 X_{t-2} + \varepsilon_t$ | 0.7935 | $r \approx -0.55, p<10^{-48}$ | **100%** (200/200) | Power = 1 |

**Visual Intuition (Figure 2):**
- Top row: Conditional density $X_t \mid X_{t-1}$ — looks similar for both
- Bottom row: Residual $e_t = X_t - \hat{X}_t(X_{t-1})$ vs $X_{t-2}$ — **Series 1: random scatter; Series 2: strong negative trend**

---

## 12. STAGE 3 REPRODUCTION RESULTS (Member 2's Kaggle Runs)

| Scenario | Data | $T, d$ | $k_{\text{fwd}}/k_{\text{bwd}}$ | $\hat{S} / \hat{c}_{0.05}$ | $p$-value | Decision | Matches Paper? |
|----------|------|--------|--------------------------------|---------------------------|-----------|----------|----------------|
| **3A: Temperature** | `7cityMonth.dat` (deseasonalized) | 540, 7 | 7 / 7 | 3.4051 / 3.6793 | **0.203** | Accept $H_0$ | ✓ (Paper: 0.110) |
| **3B: VAR(3) Model 1** | Simulated, seed=0 | 500, 3 | 3 / 3 | 3.3048 / 3.1613 | **0.024** | Reject $H_0$ | ✓ (True order=3) |

**Note:** Small $p$-value difference on Temperature (0.203 vs 0.110) is expected due to TF 2.21 vs 2.1.3, random seed, and Monte Carlo noise — **statistical decision identical**.

---

## 13. STATISTICAL INTERPRETATION OF OUTPUTS

- **$\hat{S}$ (Test Statistic):** Maximum standardized deviation between empirical and synthetic CCFs across all $B=1000$ projections and lags $q=2..10$. Under $H_0$, only finite-sample noise; under $H_A$, systematic bias from omitted lags.
- **$\hat{c}_\alpha$ (Critical Value):** $(1-\alpha)$-quantile of bootstrap distribution. `VAR(1)`: $\hat{S} \approx 2.25 < 2.70$; `Temperature`: $3.41 < 3.68$; `VAR(2)`: $6.41 > 2.90$; `VAR(3)`: $3.30 > 3.16$.
- **$p$-value:** Proportion of bootstrap stats $\ge |\hat{S}|$. Uniform on $U(0,1)$ under $H_0$ (empirical: mean 0.498, median 0.500).
- **Type I Error:** 4.5% at $\alpha=5\%$ — well controlled.
- **Power:** 100% for clear violations (VAR(2), VAR(3)).

---

## 14. HANDOFF TO MEMBER 1 (THEORY & VISUAL EXAMPLES)

**Provide:**
- 200-seed summary table (VAR(1) vs VAR(2))
- Stage 3 reproduction results (Temperature, VAR(3))
- Visual intuition: Figure 2 (conditional density match vs residual trend)
- Bilingual reference: `Noi_dung_trong_tam_Zhou_2023_Song_Ngu.md` for theory explanation

**Member 1 Uses For:**
- Phase 2: Visual example of Markov vs non-Markov
- Phase 3: Plain-language explanation of forward-backward generative testing
- Phase 4: Final thesis editing & coherence

---

## 15. HANDOFF TO MEMBER 3 (NEW DOMAIN & COMPARISON)

**Provide:**
- **Pipeline:** `markov_test_kaggle.py` with `MarkovTestConfig` class
- **Input Format:** `series` = numpy 2D array `(T, d)`, `float64`, no NaN/Inf, deseasonalized if needed
- **Standard Config:** (see Section 10)
- **Usage:**
  ```python
  from markov_test_kaggle import MarkovTestConfig, run_real_cv, run_real_test
  import numpy as np
  
  series = np.load("domain_new_data.npy")  # (T, d)
  config = MarkovTestConfig(n_obs=series.shape[0], x_dims=series.shape[1])
  k_fwd, k_bwd = run_real_cv(config, series)
  config.k_forward, config.k_backward = k_fwd, k_bwd
  result = run_real_test(config, series)
  # result: p_value, s_hat, c_alpha, k_forward, k_backward, reject_h0
  ```

**Reference Results for Comparison:**
| Dataset | $p$-value | Decision |
|---------|-----------|----------|
| Temperature (Paper) | 0.110 | Accept $H_0$ |
| Temperature (Repro) | 0.203 | Accept $H_0$ |
| VAR(3) seed=0 | 0.024 | Reject $H_0$ |

**Member 3 Delivers:** New domain $p$-value, decision, comparison table, interpretation.

---

## 16. QUICK REFERENCE — FILE LOCATIONS IN REPO

```
DS101_Thesis_GitHub/
├── Thanh_vien_2_Phan_cong/
│   ├── markov_test/                           # Original author repo
│   │   ├── markov_test/REAL.py                # Core functions: real_cv, real
│   │   ├── data/7cityMonth.dat                # Temperature data (540×7)
│   │   └── command.ls                         # Original run commands
│   ├── Thanh_vien_2_Thuc_nghiem/
│   │   ├── Bao_cao_Tong_hop_Thanh_vien_2.md   # Full 4-phase report
│   │   ├── data/
│   │   │   ├── stage2_var1_markov.npy         # VAR(1) series (600×2)
│   │   │   ├── stage2_var2_nonmarkov.npy      # VAR(2) series (600×2)
│   │   │   ├── stage3_temp_7city_deseasonalized.npy  # Temp (540×7)
│   │   │   └── stage3_var3_paper_seed0.npy    # VAR(3) (500×3)
│   │   ├── figures/                           # 4 PNGs: trajectories, intuition, temp, 200-seeds
│   │   ├── kaggle/
│   │   │   ├── markov_test_kaggle.py          # SELF-CONTAINED TF 2.x MODULE
│   │   │   ├── run_all_stages_kaggle.py       # Full pipeline script
│   │   │   └── kaggle_markov_test_tv2.ipynb   # Kaggle notebook
│   │   └── scripts/test_local_pipeline.py     # Verification: math equivalence < 1e-10
│   ├── Huong_dan_Zhou_2023_va_Scope_Thanh_vien_2.md  # This scope guide
│   └── Noi_dung_trong_tam_Zhou_2023_Song_Ngu.md      # Bilingual theory reference
```

---

## 17. TL;DR — MEMBER 2'S SCOPE IN ONE PARAGRAPH

**Member 2 delivers:** A verified, self-contained TensorFlow 2.x implementation of the Zhou et al. (2023) order-1 Markov test using doubly-robust MDN forward/backward generators. The lightweight scenario runs `real_cv → real` on the Temperature dataset (`7cityMonth.dat`, 540×7) reproducing the paper's "accept $H_0$" conclusion ($p \approx 0.2$ vs paper's 0.11). The module `markov_test_kaggle.py` exposes a clean `MarkovTestConfig` + `run_real_cv` + `run_real_test` API accepting a `(T, d)` numpy array, with all paper hyperparameters ($L=3, B=1000, M=100, Q=10, \text{CV } G \in \{1,3,5,7\}$) as defaults. Member 3 only needs to preprocess their domain data to a clean `(T, d)` float64 array and call the three functions. Member 1 receives the simulation evidence (VAR(1) Type I = 4.5%, VAR(2) Power = 100%) and visual intuition (residuals vs $X_{t-2}$) for thesis exposition.