"""
block-sparse BSLMM — Gibbs sampler with block-level activation.

Extends the standard BSLMM Gibbs sampler (bsbslmm/bslmm_mcmc.py) with a
block-level binary indicator z_b ∈ {0, 1}, structured so that SNPs in
inactive blocks are deterministically zeroed:

    y = X β + g + ε
    β_j  ∼ z_{b(j)} · [ π_s · N(0, σ² σ_a²) + (1 − π_s) · δ_0 ]
            + (1 − z_{b(j)}) · δ_0
    z_b  ∼ Bernoulli(π_block)
    g    ∼ N(0, σ² σ_b² K)
    ε    ∼ N(0, σ² I_n)

Block hierarchy: a block must be active (z_b = 1) for any of its SNPs
to contribute. SNPs in inactive blocks have γ_j ≡ 0 by construction.

Hyperpriors:
    σ², σ_a², σ_b²: Inverse-Gamma (same as BSLMM)
    π_s          : Beta(1, 1) on [1/p, 1)        (within-block sparsity)
    π_block      : Beta(1, 1) on [1/B, 1)        (block sparsity)

Gibbs steps per iteration:
    1. For each block b:
         a. Update z_b | rest: marginal likelihood ratio integrating out
            the block's γ and β (under z_b=1 vs z_b=0, the block makes
            zero contribution either way if z_b=0).
         b. If z_b = 1, run per-SNP (γ_j, β_j) Gibbs scan inside the block.
            If z_b = 0, set all γ_j = 0, β_j = 0 in the block.
    2. Sample g | rest      (rotated basis)
    3. σ², σ_a², σ_b²       (Inverse-Gamma)
    4. π_s, π_block         (Beta-Bernoulli)

Output is the posterior mean β = E[β | y], a (p,) vector ready for
prediction X·β on held-out data.
"""

import numpy as np
from scipy.stats import invgamma
from typing import Optional, Tuple, List

from .bslmm_mcmc import _eigendecompose_K, _sample_g_rot
from ._mcmc_kernel import (
    gibbs_scan_block_inplace,
    block_marginal_z1_loglik,
    force_block_zero,
)


def bsbslmm_block_only_gibbs(
    X: np.ndarray,
    y: np.ndarray,
    block_indices: List[np.ndarray],
    n_iter: int = 2000,
    n_burn: int = 1000,
    n_thin: int = 10,
    seed: int = 42,
    # Hyperprior parameters
    a_e: float = 1.0,    b_e: float = 0.1,
    a_a: float = 2.0,    b_a: float = 0.1,
    a_b: float = 2.0,    b_b: float = 0.1,
    # Initial values
    pi_s_init: Optional[float] = None,
    pi_block_init: float = 0.3,
    sigma2_init: Optional[float] = None,
    sigma_a2_init: float = 0.1,
    sigma_b2_init: float = 0.1,
    verbose: bool = False,
) -> dict:
    """block-sparse BSLMM Gibbs sampler.

    Args:
        X: (n, p) standardised design matrix.
        y: (n,) standardised response.
        block_indices: list of arrays, each containing the column indices
            of one block. Must partition {0, ..., p-1}.
        n_iter, n_burn, n_thin: MCMC schedule.

    Returns:
        dict with keys:
            'beta_mean':       (p,) posterior mean β
            'gamma_mean':      (p,) posterior inclusion probability E[γ_j]
            'zeta_mean':       (n_blocks,) posterior block activation E[z_b]
            'pi_s_mean', 'pi_block_mean'
            'sigma2_mean', 'sigma_a2_mean', 'sigma_b2_mean'
            traces
    """
    rng = np.random.RandomState(seed)
    n, p = X.shape
    n_blocks = len(block_indices)

    eigvals, eigvecs = _eigendecompose_K(X)
    X_rot = eigvecs.T @ X
    y_rot = eigvecs.T @ y

    # Initial values
    pi_s = pi_s_init if pi_s_init is not None else 0.05
    pi_block = pi_block_init
    sigma2 = sigma2_init if sigma2_init is not None else float(np.var(y))
    sigma_a2 = sigma_a2_init
    sigma_b2 = sigma_b2_init

    gamma = np.zeros(p, dtype=np.bool_)
    beta = np.zeros(p)
    zeta = np.zeros(n_blocks, dtype=np.bool_)
    g_rot = np.zeros(n)

    xtx_rot_diag = np.sum(X_rot ** 2, axis=0)
    # Ensure C-contiguous float64 for the Numba kernel
    X_rot_c = np.ascontiguousarray(X_rot, dtype=np.float64)
    block_indices_int64 = [np.asarray(idx, dtype=np.int64) for idx in block_indices]

    samples = []
    pi_s_trace, pi_block_trace = [], []
    s2_trace, sa2_trace, sb2_trace = [], [], []
    n_active_snps_trace, n_active_blocks_trace = [], []

    for it in range(n_iter):
        log_pi_s = np.log(pi_s) if pi_s > 1e-12 else -1e6
        log_one_minus_pi_s = np.log1p(-pi_s) if pi_s < 1 - 1e-12 else -1e6
        log_pi_block = np.log(pi_block) if pi_block > 1e-12 else -1e6
        log_one_minus_pi_block = np.log1p(-pi_block) if pi_block < 1 - 1e-12 else -1e6

        # ----- 1. Block-by-block: z_b decision, then per-SNP scan inside -----
        # Maintain a single global r_rot = y_rot - X_rot β - g_rot.
        # For each block, compute r_minus_b locally (only for z_b decision),
        # then if active call the Numba kernel for the per-SNP scan.
        r_rot = y_rot - X_rot_c @ beta - g_rot

        for b in range(n_blocks):
            idx = block_indices_int64[b]
            k_b = len(idx)

            # ---- 1a. z_b update ----
            r_minus_b = r_rot + X_rot_c[:, idx] @ beta[idx]
            log_like_z0 = -0.5 * float(r_minus_b @ r_minus_b) / sigma2
            inc = block_marginal_z1_loglik(
                X_rot_c, idx, r_minus_b, xtx_rot_diag,
                sigma2, sigma_a2, log_pi_s, log_one_minus_pi_s,
            )
            log_like_z1 = log_like_z0 + inc

            log_p_z1 = log_pi_block + log_like_z1
            log_p_z0 = log_one_minus_pi_block + log_like_z0
            log_norm = np.logaddexp(log_p_z1, log_p_z0)
            p_block_on = np.exp(log_p_z1 - log_norm)
            new_z = rng.uniform() < p_block_on
            zeta[b] = new_z

            if new_z:
                # ---- 1b. Active block: Numba-jitted per-SNP scan ----
                u_gate = rng.uniform(size=k_b)
                z_normal = rng.standard_normal(size=k_b)
                gibbs_scan_block_inplace(
                    X_rot_c, idx, r_rot, beta, gamma, xtx_rot_diag,
                    sigma2, sigma_a2, log_pi_s, log_one_minus_pi_s,
                    u_gate, z_normal,
                )
            else:
                force_block_zero(X_rot_c, idx, r_rot, beta, gamma)

        # ----- 2. Sample polygenic g -----
        y_minus_Xb_rot = y_rot - X_rot @ beta
        g_rot = _sample_g_rot(y_minus_Xb_rot, eigvals, sigma2, sigma_b2, rng)

        # ----- 3. Sample σ² | rest -----
        n_active_snps = int(np.sum(gamma))
        residual = y_rot - X_rot @ beta - g_rot
        ssr = float(residual @ residual)
        slab_quad = float(beta[gamma] @ beta[gamma]) / sigma_a2 if n_active_snps > 0 else 0.0
        safe_lambda = np.maximum(eigvals, 1e-10)
        poly_quad = float(np.sum(g_rot ** 2 / (sigma_b2 * safe_lambda)))
        n_eff_poly = int(np.sum(eigvals > 1e-10))

        a_post = a_e + 0.5 * (n + n_active_snps + n_eff_poly)
        b_post = b_e + 0.5 * (ssr + slab_quad + poly_quad)
        # Clamp to keep invgamma well-defined under numerical oddities
        a_post = max(a_post, 1.001)
        b_post = float(np.clip(b_post if np.isfinite(b_post) else b_e,
                               1e-6, 1e12))
        sigma2 = float(invgamma.rvs(a_post, scale=b_post, random_state=rng))
        sigma2 = float(np.clip(sigma2, 1e-8, 1e6))

        # ----- 4. Sample σ_a² -----
        if n_active_snps > 0:
            a_post = a_a + 0.5 * n_active_snps
            b_post = b_a + 0.5 * float(beta[gamma] @ beta[gamma]) / sigma2
        else:
            a_post = a_a
            b_post = b_a
        a_post = max(a_post, 1.001)
        b_post = float(np.clip(b_post if np.isfinite(b_post) else b_a,
                               1e-6, 1e12))
        sigma_a2 = float(invgamma.rvs(a_post, scale=b_post, random_state=rng))
        sigma_a2 = float(np.clip(sigma_a2, 1e-8, 1e6))

        # ----- 5. Sample σ_b² -----
        a_post = a_b + 0.5 * n_eff_poly
        b_post = b_b + 0.5 * float(np.sum(g_rot ** 2 / safe_lambda)) / sigma2
        a_post = max(a_post, 1.001)
        b_post = float(np.clip(b_post if np.isfinite(b_post) else b_b,
                               1e-6, 1e12))
        sigma_b2 = float(invgamma.rvs(a_post, scale=b_post, random_state=rng))
        sigma_b2 = float(np.clip(sigma_b2, 1e-8, 1e6))

        # ----- 6. Sample π_s, π_block -----
        # π_s | γ (across all active blocks): conjugate Beta
        n_active_blocks = int(np.sum(zeta))
        if n_active_blocks > 0:
            # Total possible SNPs in active blocks
            n_in_active = sum(len(block_indices[b]) for b in range(n_blocks) if zeta[b])
            n_active_in_active = int(np.sum(gamma))  # γ=1 only inside z=1 blocks
            a_pis = 1.0 + n_active_in_active
            b_pis = 1.0 + (n_in_active - n_active_in_active)
            pi_s = float(rng.beta(a_pis, b_pis))
            pi_s = min(max(pi_s, 1.0 / p), 1.0 - 1.0 / max(p, 100))

        # π_block | z: conjugate Beta
        a_pib = 1.0 + n_active_blocks
        b_pib = 1.0 + (n_blocks - n_active_blocks)
        pi_block = float(rng.beta(a_pib, b_pib))
        pi_block = min(max(pi_block, 1.0 / max(n_blocks, 10)),
                       1.0 - 1.0 / max(n_blocks, 10))

        # ----- 7. Store sample -----
        if it >= n_burn and (it - n_burn) % n_thin == 0:
            samples.append({
                'beta': beta.copy(),
                'gamma': gamma.copy(),
                'zeta': zeta.copy(),
                'pi_s': pi_s, 'pi_block': pi_block,
                'sigma2': sigma2,
                'sigma_a2': sigma_a2,
                'sigma_b2': sigma_b2,
                'g_rot': g_rot.copy(),
            })

        pi_s_trace.append(pi_s)
        pi_block_trace.append(pi_block)
        s2_trace.append(sigma2)
        sa2_trace.append(sigma_a2)
        sb2_trace.append(sigma_b2)
        n_active_snps_trace.append(n_active_snps)
        n_active_blocks_trace.append(n_active_blocks)

        if verbose and it % max(n_iter // 20, 1) == 0:
            print(f'  iter {it:>5d}: π_s={pi_s:.4f} π_block={pi_block:.4f} '
                  f'σ²={sigma2:.4f} σ_a²={sigma_a2:.4f} σ_b²={sigma_b2:.4f} '
                  f'snps={n_active_snps}/{p} blocks={n_active_blocks}/{n_blocks}',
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
        'pi_s_mean': float(np.mean([s['pi_s'] for s in samples])) if samples else float(pi_s),
        'pi_block_mean': float(np.mean([s['pi_block'] for s in samples])) if samples else float(pi_block),
        'sigma2_mean': float(np.mean([s['sigma2'] for s in samples])) if samples else float(sigma2),
        'sigma_a2_mean': float(np.mean([s['sigma_a2'] for s in samples])) if samples else float(sigma_a2),
        'sigma_b2_mean': float(np.mean([s['sigma_b2'] for s in samples])) if samples else float(sigma_b2),
        'n_samples': len(samples),
        'n_active_snps_trace': np.array(n_active_snps_trace),
        'n_active_blocks_trace': np.array(n_active_blocks_trace),
        'pi_s_trace': np.array(pi_s_trace),
        'pi_block_trace': np.array(pi_block_trace),
    }


def predict_bsbslmm_block_only(X_test, X_train, y_train, result):
    """Predict y_test using bsBSLMM posterior mean β + BLUP polygenic."""
    from .bslmm_mcmc import predict_bslmm
    # Same prediction logic — β already encodes block/SNP structure via 0s.
    return predict_bslmm(X_test, X_train, y_train, result)
