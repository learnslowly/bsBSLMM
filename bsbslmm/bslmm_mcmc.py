"""
BSLMM (Zhou et al. 2013) — Gibbs sampler in Python.

Pure BSLMM with per-SNP spike-and-slab + polygenic background:

    y = X β + g + ε
    β_j ∼ π · N(0, σ² σ_a²) + (1 − π) · δ_0
    g  ∼ N(0, σ² σ_b² K)             K = X Xᵀ / p
    ε  ∼ N(0, σ² I_n)

Hyperpriors (following Zhou et al. and GEMMA defaults):
    σ²    ∼ IG(a_e, b_e)             (residual)
    σ_a²  ∼ IG(a_a, b_a)             (slab)
    σ_b²  ∼ IG(a_b, b_b)             (polygenic)
    log π ∼ Uniform(log(1/p), 0)     (sparsity)

We work in the eigenbasis of K to make the polygenic update cheap:
    K = U Λ Uᵀ, so g = U·g_rot, with g_rot ∼ N(0, σ² σ_b² Λ).

The sampler is exact for the spike-and-slab inclusions (joint γ_j, β_j
update via marginalisation), and uses standard Gibbs steps for the
hyperparameters. Reference implementation — slow but correct. Targets
verification against GEMMA's BSLMM, not throughput.

Output is the posterior mean β = E[β | y], a (p,) vector ready for
prediction X·β on held-out data.
"""

import numpy as np
from scipy.stats import invgamma
from typing import Optional, Tuple

from ._mcmc_kernel import gibbs_scan_block_inplace


# =========================================================================
# Helpers
# =========================================================================

def _eigendecompose_K(X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """K = X X^T / p, return eigvals, eigvecs (n×n)."""
    n, p = X.shape
    K = X @ X.T / p
    evals, evecs = np.linalg.eigh(K)
    evals = np.maximum(evals, 0.0)
    return evals, evecs


def _sample_g_rot(y_minus_Xb: np.ndarray, eigvals: np.ndarray,
                  sigma2: float, sigma_b2: float, rng) -> np.ndarray:
    """Sample g in rotated basis: g_rot ∼ N(μ, Σ) where
        Σ = (1/σ² · I + 1/(σ²·σ_b²·Λ))⁻¹     (in rotated basis)
        μ = Σ · (1/σ²) · y_rot_minus_Xb
    Returns g_rot (n,).
    """
    # Precision diagonal: 1/σ² + 1/(σ² σ_b² λ_i) = (1 + 1/(σ_b² λ_i)) / σ²
    # but we have to handle λ_i = 0 carefully (no polygenic prior there)
    safe_lambda = np.maximum(eigvals, 1e-10)
    prec_diag = (1.0 / sigma2) + 1.0 / (sigma2 * sigma_b2 * safe_lambda)
    # Where λ_i ≈ 0, the prior is infinitely tight (variance 0), so g_rot = 0.
    var_diag = 1.0 / prec_diag
    var_diag[eigvals < 1e-10] = 0.0
    mean_diag = var_diag * (y_minus_Xb / sigma2)
    g_rot = mean_diag + np.sqrt(var_diag) * rng.standard_normal(len(eigvals))
    return g_rot


def _logit(p):  # numerically safe
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p) - np.log(1 - p)


# =========================================================================
# Main sampler
# =========================================================================

def bslmm_gibbs(
    X: np.ndarray,
    y: np.ndarray,
    n_iter: int = 5000,
    n_burn: int = 2000,
    n_thin: int = 10,
    seed: int = 42,
    # Hyperprior parameters (defaults match GEMMA)
    a_e: float = 1.0,    b_e: float = 0.1,
    a_a: float = 2.0,    b_a: float = 0.1,
    a_b: float = 2.0,    b_b: float = 0.1,
    # Initial values
    pi_init: Optional[float] = None,
    sigma2_init: Optional[float] = None,
    sigma_a2_init: float = 0.1,
    sigma_b2_init: float = 0.1,
    # Reporting
    verbose: bool = False,
) -> dict:
    """Run BSLMM Gibbs sampler.

    Args:
        X: (n, p) standardised design matrix.
        y: (n,) standardised response.
        n_iter: total MCMC iterations (including burn-in).
        n_burn: burn-in iterations to discard.
        n_thin: keep every n_thin sample.

    Returns:
        dict with keys:
            'beta_mean':     (p,) posterior mean of β (with γ marginalised)
            'gamma_mean':    (p,) posterior inclusion probability E[γ_j]
            'pi_mean':       posterior mean of π
            'sigma2_mean':   posterior mean of σ²
            'sigma_a2_mean': posterior mean of σ_a²
            'sigma_b2_mean': posterior mean of σ_b²
            'h2_polygenic':  σ_b²·tr(K)/(σ_b²·tr(K) + σ_a²·#active + σ²) (approx)
            'samples':       list of dicts (one per kept sample)
    """
    rng = np.random.RandomState(seed)
    n, p = X.shape

    # Eigendecompose once
    eigvals, eigvecs = _eigendecompose_K(X)
    X_rot = eigvecs.T @ X            # (n, p) rotated design
    y_rot = eigvecs.T @ y            # (n,) rotated response

    # Initialise
    pi = pi_init if pi_init is not None else 1.0 / max(p, 100)
    sigma2 = sigma2_init if sigma2_init is not None else float(np.var(y))
    sigma_a2 = sigma_a2_init
    sigma_b2 = sigma_b2_init

    gamma = np.zeros(p, dtype=np.bool_)           # inclusion indicators
    beta = np.zeros(p)                            # current β
    g_rot = np.zeros(n)                           # polygenic in rotated basis

    # Precompute X_rot column norms (used in γ update)
    xtx_rot_diag = np.sum(X_rot ** 2, axis=0)    # (p,) — X_j^T X_j (basis-invariant)

    # Single-block index = all SNPs (for kernel call)
    all_idx = np.arange(p, dtype=np.int64)

    # Ensure X_rot is contiguous float64 for the kernel
    X_rot_c = np.ascontiguousarray(X_rot, dtype=np.float64)

    samples = []
    pi_trace, s2_trace, sa2_trace, sb2_trace, n_active_trace = [], [], [], [], []

    log_pi_lo = np.log(1.0 / p)
    log_pi_hi = 0.0

    for it in range(n_iter):
        # ----- 1. Update γ_j and β_j jointly via Numba kernel -----
        r_rot = y_rot - X_rot_c @ beta - g_rot
        log_one_minus_pi = np.log1p(-pi) if pi < 1 - 1e-12 else -1e6
        log_pi = np.log(pi) if pi > 1e-12 else -1e6

        # Pre-generate RNG draws for the kernel (deterministic given rng state)
        u_gate = rng.uniform(size=p)
        z_normal = rng.standard_normal(size=p)
        gibbs_scan_block_inplace(
            X_rot_c, all_idx, r_rot, beta, gamma, xtx_rot_diag,
            sigma2, sigma_a2, log_pi, log_one_minus_pi,
            u_gate, z_normal,
        )

        # ----- 2. Sample polygenic g (in rotated basis) -----
        y_minus_Xb_rot = y_rot - X_rot @ beta
        g_rot = _sample_g_rot(y_minus_Xb_rot, eigvals, sigma2, sigma_b2, rng)

        # ----- 3. Sample σ² | rest -----
        # Likelihood: residual_rot = y_rot - X_rot β - g_rot ∼ N(0, σ² I)
        # Plus the slab term: β_active ∼ N(0, σ² σ_a²)
        # Plus the polygenic term: g_rot_i ∼ N(0, σ² σ_b² λ_i)
        # Joint posterior: σ² ∼ IG(a_e + something, b_e + something)
        n_active = int(np.sum(gamma))
        residual = y_rot - X_rot @ beta - g_rot
        ssr = float(residual @ residual)                   # likelihood SSR
        slab_quad = float(beta[gamma] @ beta[gamma]) / sigma_a2 if n_active > 0 else 0.0
        # polygenic: Σ g_rot_i² / (σ_b² λ_i) for λ_i > 0
        safe_lambda = np.maximum(eigvals, 1e-10)
        poly_quad = float(np.sum(g_rot ** 2 / (sigma_b2 * safe_lambda)))
        n_eff_poly = int(np.sum(eigvals > 1e-10))

        a_post = a_e + 0.5 * (n + n_active + n_eff_poly)
        b_post = b_e + 0.5 * (ssr + slab_quad + poly_quad)
        a_post = max(a_post, 1.001)
        b_post = float(np.clip(b_post if np.isfinite(b_post) else b_e,
                               1e-6, 1e12))
        sigma2 = float(invgamma.rvs(a_post, scale=b_post, random_state=rng))
        sigma2 = float(np.clip(sigma2, 1e-8, 1e6))

        # ----- 4. Sample σ_a² | rest -----
        if n_active > 0:
            a_post = a_a + 0.5 * n_active
            b_post = b_a + 0.5 * float(beta[gamma] @ beta[gamma]) / sigma2
        else:
            a_post = a_a
            b_post = b_a
        a_post = max(a_post, 1.001)
        b_post = float(np.clip(b_post if np.isfinite(b_post) else b_a,
                               1e-6, 1e12))
        sigma_a2 = float(invgamma.rvs(a_post, scale=b_post, random_state=rng))
        sigma_a2 = float(np.clip(sigma_a2, 1e-8, 1e6))

        # ----- 5. Sample σ_b² | rest -----
        a_post = a_b + 0.5 * n_eff_poly
        b_post = b_b + 0.5 * float(np.sum(g_rot ** 2 / safe_lambda)) / sigma2
        a_post = max(a_post, 1.001)
        b_post = float(np.clip(b_post if np.isfinite(b_post) else b_b,
                               1e-6, 1e12))
        sigma_b2 = float(invgamma.rvs(a_post, scale=b_post, random_state=rng))
        sigma_b2 = float(np.clip(sigma_b2, 1e-8, 1e6))

        # ----- 6. Sample π | γ -----
        # Beta-Bernoulli: γ_j | π ∼ Bern(π); π ∼ Beta(1, 1) on the [1/p, 1] support
        # (uniform on log π is harder; use Beta as approximation)
        a_pi = 1.0 + n_active
        b_pi = 1.0 + (p - n_active)
        pi = float(rng.beta(a_pi, b_pi))
        # Truncate to [1/p, 1]
        pi = min(max(pi, 1.0 / p), 1.0 - 1.0 / max(p, 100))

        # ----- 7. Store sample -----
        if it >= n_burn and (it - n_burn) % n_thin == 0:
            samples.append({
                'beta': beta.copy(),
                'gamma': gamma.copy(),
                'pi': pi,
                'sigma2': sigma2,
                'sigma_a2': sigma_a2,
                'sigma_b2': sigma_b2,
                'g_rot': g_rot.copy(),
            })

        pi_trace.append(pi)
        s2_trace.append(sigma2)
        sa2_trace.append(sigma_a2)
        sb2_trace.append(sigma_b2)
        n_active_trace.append(n_active)

        if verbose and it % max(n_iter // 20, 1) == 0:
            print(f'  iter {it:>5d}: π={pi:.4f}, σ²={sigma2:.4f}, '
                  f'σ_a²={sigma_a2:.4f}, σ_b²={sigma_b2:.4f}, '
                  f'n_active={n_active}',
                  flush=True)

    # Posterior summaries
    if len(samples) == 0:
        # Should not happen if n_iter > n_burn
        beta_mean = beta.copy()
        gamma_mean = gamma.astype(float)
    else:
        beta_mean = np.mean([s['beta'] for s in samples], axis=0)
        gamma_mean = np.mean([s['gamma'].astype(float) for s in samples], axis=0)

    # Polygenic prediction (BLUP-style): X^T C^{-1} (y - Xβ̂) · σ_b² mean
    # For BSLMM prediction we usually just use β̂ for sparse SNPs + the BLUP
    # adjustment. To keep prediction simple we return β only; users can add
    # the polygenic part by computing the BLUP at predict time.
    pi_mean = float(np.mean([s['pi'] for s in samples])) if samples else float(pi)
    sigma2_mean = float(np.mean([s['sigma2'] for s in samples])) if samples else float(sigma2)
    sigma_a2_mean = float(np.mean([s['sigma_a2'] for s in samples])) if samples else float(sigma_a2)
    sigma_b2_mean = float(np.mean([s['sigma_b2'] for s in samples])) if samples else float(sigma_b2)

    # Approximate h² from sampled hyperparameters
    tr_K = float(np.sum(eigvals))
    poly_var = sigma_b2_mean * tr_K
    sparse_var = sigma_a2_mean * float(np.mean(gamma_mean)) * p  # rough
    total_var = poly_var + sparse_var + sigma2_mean
    h2_polygenic = poly_var / max(total_var, 1e-12)

    return {
        'beta_mean': beta_mean,
        'gamma_mean': gamma_mean,
        'pi_mean': pi_mean,
        'sigma2_mean': sigma2_mean,
        'sigma_a2_mean': sigma_a2_mean,
        'sigma_b2_mean': sigma_b2_mean,
        'h2_polygenic': h2_polygenic,
        'n_samples': len(samples),
        'pi_trace': np.array(pi_trace),
        's2_trace': np.array(s2_trace),
        'sa2_trace': np.array(sa2_trace),
        'sb2_trace': np.array(sb2_trace),
        'n_active_trace': np.array(n_active_trace),
    }


def predict_bslmm(X_test: np.ndarray, X_train: np.ndarray, y_train: np.ndarray,
                  result: dict) -> np.ndarray:
    """Predict y_test using BSLMM posterior mean β + BLUP polygenic term.

    Args:
        X_test:  (n_test, p)
        X_train: (n_train, p)
        y_train: (n_train,)
        result: output dict from bslmm_gibbs.

    Returns:
        y_pred: (n_test,)
    """
    beta = result['beta_mean']
    sigma2 = result['sigma2_mean']
    sigma_b2 = result['sigma_b2_mean']
    p = X_train.shape[1]

    # Sparse contribution
    y_pred_sparse = X_test @ beta

    # Polygenic contribution via BLUP
    K_train = X_train @ X_train.T / p
    n_train = X_train.shape[0]
    # u_hat = σ_b² · K_test_train · (σ_b² · K_train + σ²/σ_b² · I)⁻¹ · residual
    # Standard mixed-model BLUP: u = σ_g² K (σ² I + σ_g² K)⁻¹ (y - Xβ)
    sigma_g2 = sigma2 * sigma_b2  # absolute genetic variance
    C = sigma2 * np.eye(n_train) + sigma_g2 * K_train
    res = y_train - X_train @ beta
    z = np.linalg.solve(C, res)
    K_test_train = X_test @ X_train.T / p
    u_test = sigma_g2 * (K_test_train @ z)

    return y_pred_sparse + u_test
