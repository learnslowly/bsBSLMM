"""
bsBSLMM — annotation-informed per-SNP inclusion prior.

Extends the block-only sampler (bsbslmm/bsbslmm_block_only_mcmc.py) by
replacing the global scalar inclusion probability π_s with a per-SNP
inclusion prior

    logit π_{s,j} = α + β · a_j

where a_j is a per-SNP annotation feature; in this implementation a_j is
the normalised TSS distance |position_j − TSS| / 1e6 megabases, and β is
expected to load negative so that TSS-proximal SNPs receive larger π_s.

Everything else (block-level z_b, polygenic g, σ², σ_a², σ_b², π_block)
is identical to the block-only ablation. The only Gibbs-step swap is:

    BLOCK-ONLY:  π_s | γ ~ Beta(1 + n_active, 1 + n_inactive)
    bsBSLMM:     (α, β) | γ via Metropolis-Hastings on the logistic
                 likelihood

Per-SNP π_s arrays are passed into the Numba kernel via dedicated
annotation-aware sibling functions in bsbslmm/_mcmc_kernel.py.
"""

import os
import numpy as np
from scipy.stats import invgamma
from typing import Optional, List

from .bslmm_mcmc import _eigendecompose_K, _sample_g_rot
from ._mcmc_kernel import (
    gibbs_scan_block_inplace_e13,
    block_marginal_z1_loglik_e13,
    force_block_zero,
)
from ._native import HAS_NATIVE, native_block_sweep_e13


def _logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return float(np.log(p) - np.log(1 - p))


def _log_sigmoid_pair(eta):
    """Return (log σ(η), log(1 − σ(η))) elementwise, numerically safe."""
    log_pi = -np.logaddexp(0.0, -eta)
    log_one_minus_pi = -np.logaddexp(0.0, eta)
    return log_pi.clip(min=-30.0), log_one_minus_pi.clip(min=-30.0)


def _log_post_alpha_beta(alpha, beta, a_active, gamma_active,
                         prior_mean, prior_var):
    """Logistic log-posterior on (α, β) given active-block γ observations
    and a normal prior."""
    eta = alpha + beta * a_active
    # Σ_j γ_j·η_j − log(1 + e^η_j)
    log_lik = float(np.sum(gamma_active * eta - np.logaddexp(0.0, eta)))
    log_prior = (
        -0.5 * (alpha - prior_mean[0]) ** 2 / prior_var[0]
        -0.5 * (beta  - prior_mean[1]) ** 2 / prior_var[1]
    )
    return log_lik + log_prior


def _update_alpha_beta_mh(alpha, beta, gamma, zeta, block_indices, a_per_snp,
                          step_size, prior_mean, prior_var, rng,
                          n_proposals=4):
    """Random-walk MH update for (α, β). Multiple proposals per call to
    raise effective acceptance × movement.

    Returns: (alpha_new, beta_new, n_accept)
    """
    p = a_per_snp.shape[0]
    active_mask = np.zeros(p, dtype=bool)
    for b, idx in enumerate(block_indices):
        if zeta[b]:
            active_mask[idx] = True

    if not active_mask.any():
        return alpha, beta, 0

    a_active = a_per_snp[active_mask]
    g_active = gamma[active_mask].astype(np.float64)

    n_accept = 0
    log_p_old = _log_post_alpha_beta(alpha, beta, a_active, g_active,
                                     prior_mean, prior_var)
    for _ in range(n_proposals):
        alpha_new = alpha + step_size[0] * rng.standard_normal()
        beta_new  = beta  + step_size[1] * rng.standard_normal()
        log_p_new = _log_post_alpha_beta(alpha_new, beta_new,
                                         a_active, g_active,
                                         prior_mean, prior_var)
        if np.log(rng.uniform()) < log_p_new - log_p_old:
            alpha = alpha_new
            beta = beta_new
            log_p_old = log_p_new
            n_accept += 1
    return alpha, beta, n_accept


def bsbslmm_gibbs(
    X: np.ndarray,
    y: np.ndarray,
    block_indices: List[np.ndarray],
    a_per_snp: np.ndarray,        # (p,) annotation feature, default = normalised |pos - TSS| / 1e6
    n_iter: int = 5000,
    n_burn: int = 2500,
    n_thin: int = 25,
    seed: int = 42,
    a_e: float = 1.0,    b_e: float = 0.1,
    a_a: float = 2.0,    b_a: float = 0.1,
    a_b: float = 2.0,    b_b: float = 0.1,
    pi_s_init: float = 0.05,      # used only to seed alpha
    pi_block_init: float = 0.3,
    sigma2_init: Optional[float] = None,
    sigma_a2_init: float = 0.1,
    sigma_b2_init: float = 0.1,
    alpha_prior_mean: Optional[float] = None,  # default: logit(pi_s_init)
    alpha_prior_var: float = 4.0,
    beta_prior_mean: float = 0.0,
    beta_prior_var: float = 4.0,
    mh_step_alpha: float = 0.3,
    mh_step_beta: float = 0.5,
    mh_n_proposals: int = 4,
    init_state: Optional[dict] = None,
    verbose: bool = False,
    use_native: bool = False,
) -> dict:
    """bsBSLMM Gibbs sampler — TSS-distance-aware per-SNP inclusion prior.

    init_state: optional dict with any subset of keys
        {beta, gamma, zeta, g_rot, sigma2, sigma_a2, sigma_b2,
         pi_block, alpha, beta_coef}.
    Missing keys fall back to the *_init scalar defaults; this is useful
    for warm-starting the chain from a precomputed point and running a
    shorter MCMC schedule.

    use_native: if True, dispatch the per-iteration block-Gibbs sweep to
        the C++ extension at bsbslmm._native_mcmc. Default False uses the
        Numba kernels in bsbslmm._mcmc_kernel. Both paths consume the
        RNG stream in the same per-iteration order and produce
        numerically identical chains for the same seed. Can also be
        enabled by setting BSBSLMM_USE_NATIVE=1 in the environment.
        Raises RuntimeError if requested but the extension is not built
        (no silent fallback — benchmarks and production runs should fail
        loudly on misconfiguration).

        Note: this sampler pre-draws u_block / u_gate / z_normal arrays
        for every block at the start of each iteration so the RNG layout
        is identical between the Numba and C++ paths.
    """
    if not use_native and os.environ.get('BSBSLMM_USE_NATIVE') == '1':
        use_native = True
    if use_native and not HAS_NATIVE:
        raise RuntimeError(
            "use_native=True (or BSBSLMM_USE_NATIVE=1) was requested but "
            "the C++ extension bsbslmm._native_mcmc is not built. "
            "Either build it (bash scripts/build_native.sh) or pass "
            "use_native=False."
        )
    rng = np.random.RandomState(seed)
    n, p = X.shape
    n_blocks = len(block_indices)

    eigvals, eigvecs = _eigendecompose_K(X)
    X_rot = eigvecs.T @ X
    y_rot = eigvecs.T @ y

    init_state = init_state or {}

    pi_block = float(init_state.get('pi_block', pi_block_init))
    sigma2 = float(init_state.get(
        'sigma2',
        sigma2_init if sigma2_init is not None else float(np.var(y)),
    ))
    sigma_a2 = float(init_state.get('sigma_a2', sigma_a2_init))
    sigma_b2 = float(init_state.get('sigma_b2', sigma_b2_init))

    alpha_default = (alpha_prior_mean if alpha_prior_mean is not None
                     else _logit(pi_s_init))
    alpha = float(init_state.get('alpha', alpha_default))
    beta_coef = float(init_state.get('beta_coef', 0.0))
    prior_mean = (alpha if alpha_prior_mean is None else alpha_prior_mean,
                  beta_prior_mean)
    prior_var = (alpha_prior_var, beta_prior_var)
    step_size = (mh_step_alpha, mh_step_beta)

    a_per_snp = np.asarray(a_per_snp, dtype=np.float64)
    if a_per_snp.shape[0] != p:
        raise ValueError(f'a_per_snp shape {a_per_snp.shape} != p={p}')

    gamma = np.asarray(init_state.get('gamma', np.zeros(p, dtype=np.bool_)),
                       dtype=np.bool_).copy()
    beta = np.asarray(init_state.get('beta', np.zeros(p)),
                      dtype=np.float64).copy()
    # enforce consistency: β=0 wherever γ=0 (the model dictates this)
    beta[~gamma] = 0.0
    zeta = np.asarray(init_state.get('zeta', np.zeros(n_blocks, dtype=np.bool_)),
                      dtype=np.bool_).copy()
    g_rot = np.asarray(init_state.get('g_rot', np.zeros(n)),
                       dtype=np.float64).copy()

    xtx_rot_diag = np.sum(X_rot ** 2, axis=0)
    X_rot_c = np.ascontiguousarray(X_rot, dtype=np.float64)
    block_indices_int64 = [np.asarray(idx, dtype=np.int64) for idx in block_indices]

    # CSR block layout reused every iteration (and required by the C++ path).
    block_sizes = np.array([len(idx) for idx in block_indices_int64], dtype=np.int64)
    block_ptr_arr = np.empty(n_blocks + 1, dtype=np.int64)
    block_ptr_arr[0] = 0
    np.cumsum(block_sizes, out=block_ptr_arr[1:])
    block_snp_idx_arr = (
        np.concatenate(block_indices_int64).astype(np.int64)
        if n_blocks > 0
        else np.empty(0, dtype=np.int64)
    )
    total_block_snps = int(block_ptr_arr[-1])

    # F-order X_rot for the C++ path's column-stride-1 access. Built once
    # so the per-iteration cost is zero. The Numba path keeps using
    # X_rot_c (C-order).
    X_rot_F = np.asfortranarray(X_rot_c) if use_native else None

    samples = []
    alpha_trace, beta_trace = [], []
    pi_block_trace, s2_trace, sa2_trace, sb2_trace = [], [], [], []
    n_active_snps_trace, n_active_blocks_trace = [], []
    mh_accepts = 0

    for it in range(n_iter):
        # Build per-SNP log π_s arrays from current (α, β)
        eta_snp = alpha + beta_coef * a_per_snp
        log_pi_s_arr, log_one_minus_pi_s_arr = _log_sigmoid_pair(eta_snp)
        log_pi_s_arr = np.ascontiguousarray(log_pi_s_arr, dtype=np.float64)
        log_one_minus_pi_s_arr = np.ascontiguousarray(log_one_minus_pi_s_arr, dtype=np.float64)

        log_pi_block = np.log(pi_block) if pi_block > 1e-12 else -1e6
        log_one_minus_pi_block = np.log1p(-pi_block) if pi_block < 1 - 1e-12 else -1e6

        # ----- 1. Block-by-block: z_b decision then per-SNP scan -----
        r_rot = y_rot - X_rot_c @ beta - g_rot

        # RNG pre-draws — fixed layout so the native and Numba paths
        # consume identical bytes from the stream. Always drawn for every
        # block (even blocks that end up with z_b=0), so seed-replay is
        # implementation-agnostic.
        u_block_arr = rng.uniform(size=n_blocks)
        u_gate_arr = rng.uniform(size=total_block_snps)
        z_normal_arr = rng.standard_normal(size=total_block_snps)

        if use_native:
            native_block_sweep_e13(
                X_rot_F, beta, gamma, zeta, r_rot,
                xtx_rot_diag, block_ptr_arr, block_snp_idx_arr,
                log_pi_s_arr, log_one_minus_pi_s_arr,
                sigma2, sigma_a2, pi_block,
                u_block_arr, u_gate_arr, z_normal_arr,
            )
        else:
            for b in range(n_blocks):
                idx = block_indices_int64[b]
                off = int(block_ptr_arr[b])
                k_b = len(idx)

                r_minus_b = r_rot + X_rot_c[:, idx] @ beta[idx]
                log_like_z0 = -0.5 * float(r_minus_b @ r_minus_b) / sigma2
                inc = block_marginal_z1_loglik_e13(
                    X_rot_c, idx, r_minus_b, xtx_rot_diag,
                    sigma2, sigma_a2, log_pi_s_arr, log_one_minus_pi_s_arr,
                )
                log_like_z1 = log_like_z0 + inc

                log_p_z1 = log_pi_block + log_like_z1
                log_p_z0 = log_one_minus_pi_block + log_like_z0
                log_norm = np.logaddexp(log_p_z1, log_p_z0)
                p_block_on = np.exp(log_p_z1 - log_norm)
                new_z = u_block_arr[b] < p_block_on
                zeta[b] = new_z

                if new_z:
                    gibbs_scan_block_inplace_e13(
                        X_rot_c, idx, r_rot, beta, gamma, xtx_rot_diag,
                        sigma2, sigma_a2, log_pi_s_arr, log_one_minus_pi_s_arr,
                        u_gate_arr[off:off + k_b],
                        z_normal_arr[off:off + k_b],
                    )
                else:
                    force_block_zero(X_rot_c, idx, r_rot, beta, gamma)

        # ----- 2. Sample polygenic g -----
        y_minus_Xb_rot = y_rot - X_rot @ beta
        g_rot = _sample_g_rot(y_minus_Xb_rot, eigvals, sigma2, sigma_b2, rng)

        # ----- 3. σ² | rest -----
        n_active_snps = int(np.sum(gamma))
        residual = y_rot - X_rot @ beta - g_rot
        ssr = float(residual @ residual)
        slab_quad = float(beta[gamma] @ beta[gamma]) / sigma_a2 if n_active_snps > 0 else 0.0
        safe_lambda = np.maximum(eigvals, 1e-10)
        poly_quad = float(np.sum(g_rot ** 2 / (sigma_b2 * safe_lambda)))
        n_eff_poly = int(np.sum(eigvals > 1e-10))

        a_post = max(a_e + 0.5 * (n + n_active_snps + n_eff_poly), 1.001)
        b_post = float(np.clip(b_e + 0.5 * (ssr + slab_quad + poly_quad), 1e-6, 1e12))
        sigma2 = float(np.clip(invgamma.rvs(a_post, scale=b_post, random_state=rng),
                               1e-8, 1e6))

        # ----- 4. σ_a² -----
        if n_active_snps > 0:
            a_post = max(a_a + 0.5 * n_active_snps, 1.001)
            b_post = float(np.clip(b_a + 0.5 * float(beta[gamma] @ beta[gamma]) / sigma2,
                                   1e-6, 1e12))
        else:
            a_post = max(a_a, 1.001)
            b_post = float(np.clip(b_a, 1e-6, 1e12))
        sigma_a2 = float(np.clip(invgamma.rvs(a_post, scale=b_post, random_state=rng),
                                 1e-8, 1e6))

        # ----- 5. σ_b² -----
        a_post = max(a_b + 0.5 * n_eff_poly, 1.001)
        b_post = float(np.clip(b_b + 0.5 * float(np.sum(g_rot ** 2 / safe_lambda)) / sigma2,
                               1e-6, 1e12))
        sigma_b2 = float(np.clip(invgamma.rvs(a_post, scale=b_post, random_state=rng),
                                 1e-8, 1e6))

        # ----- 6. (α, β) MH update -----
        alpha, beta_coef, n_acc = _update_alpha_beta_mh(
            alpha, beta_coef, gamma, zeta, block_indices_int64, a_per_snp,
            step_size, prior_mean, prior_var, rng,
            n_proposals=mh_n_proposals,
        )
        mh_accepts += n_acc

        # ----- 7. π_block | z (still Beta-Bernoulli) -----
        n_active_blocks = int(np.sum(zeta))
        a_pib = 1.0 + n_active_blocks
        b_pib = 1.0 + (n_blocks - n_active_blocks)
        pi_block = float(rng.beta(a_pib, b_pib))
        pi_block = min(max(pi_block, 1.0 / max(n_blocks, 10)),
                       1.0 - 1.0 / max(n_blocks, 10))

        # ----- 8. Store sample -----
        if it >= n_burn and (it - n_burn) % n_thin == 0:
            samples.append({
                'beta': beta.copy(),
                'gamma': gamma.copy(),
                'zeta': zeta.copy(),
                'alpha': alpha, 'beta_coef': beta_coef,
                'pi_block': pi_block,
                'sigma2': sigma2, 'sigma_a2': sigma_a2, 'sigma_b2': sigma_b2,
                'g_rot': g_rot.copy(),
            })

        alpha_trace.append(alpha)
        beta_trace.append(beta_coef)
        pi_block_trace.append(pi_block)
        s2_trace.append(sigma2)
        sa2_trace.append(sigma_a2)
        sb2_trace.append(sigma_b2)
        n_active_snps_trace.append(n_active_snps)
        n_active_blocks_trace.append(n_active_blocks)

        if verbose and it % max(n_iter // 20, 1) == 0:
            mean_pi_s = float(np.mean(np.exp(log_pi_s_arr)))
            print(f'  iter {it:>5d}: α={alpha:+.3f} β={beta_coef:+.3f} '
                  f'mean π_s={mean_pi_s:.4f} π_block={pi_block:.3f} '
                  f'σ²={sigma2:.3f} σ_a²={sigma_a2:.3f} σ_b²={sigma_b2:.3f} '
                  f'snps={n_active_snps}/{p} blocks={n_active_blocks}/{n_blocks} '
                  f'mh_acc={mh_accepts}',
                  flush=True)

    if len(samples) == 0:
        beta_mean = beta.copy()
        beta_std = np.zeros(p)
        beta_q025 = beta.copy()
        beta_q975 = beta.copy()
        gamma_mean = gamma.astype(float)
        zeta_mean = zeta.astype(float)
    else:
        beta_arr = np.array([s['beta'] for s in samples])
        beta_mean = beta_arr.mean(axis=0)
        beta_std = beta_arr.std(axis=0, ddof=0)
        beta_q025 = np.quantile(beta_arr, 0.025, axis=0)
        beta_q975 = np.quantile(beta_arr, 0.975, axis=0)
        gamma_mean = np.mean([s['gamma'].astype(float) for s in samples], axis=0)
        zeta_mean = np.mean([s['zeta'].astype(float) for s in samples], axis=0)

    return {
        'beta_mean': beta_mean,
        'beta_std': beta_std,
        'beta_q025': beta_q025,
        'beta_q975': beta_q975,
        'gamma_mean': gamma_mean,
        'zeta_mean': zeta_mean,
        'alpha_mean': float(np.mean([s['alpha'] for s in samples])) if samples else float(alpha),
        'beta_coef_mean': float(np.mean([s['beta_coef'] for s in samples])) if samples else float(beta_coef),
        'pi_block_mean': float(np.mean([s['pi_block'] for s in samples])) if samples else float(pi_block),
        'sigma2_mean': float(np.mean([s['sigma2'] for s in samples])) if samples else float(sigma2),
        'sigma_a2_mean': float(np.mean([s['sigma_a2'] for s in samples])) if samples else float(sigma_a2),
        'sigma_b2_mean': float(np.mean([s['sigma_b2'] for s in samples])) if samples else float(sigma_b2),
        'n_samples': len(samples),
        'mh_accepts': mh_accepts,
        'mh_total_proposals': n_iter * mh_n_proposals,
        'alpha_trace': np.array(alpha_trace),
        'beta_trace': np.array(beta_trace),
        'n_active_snps_trace': np.array(n_active_snps_trace),
        'n_active_blocks_trace': np.array(n_active_blocks_trace),
    }


def predict_bsbslmm(X_test, X_train, y_train, result):
    """Predict y_test using the bsBSLMM posterior mean β + BLUP polygenic."""
    from .bslmm_mcmc import predict_bslmm
    return predict_bslmm(X_test, X_train, y_train, result)
