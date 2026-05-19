"""
Core kernel for BSLMM/bsBSLMM Gibbs sampler — Numba-jitted hot loop.

This module contains the per-block per-SNP Gibbs scan and a few related
inner loops. Everything in this file is *implementation*, not model
logic — model variants in bslmm_mcmc.py and bsbslmm_block_only_mcmc.py call into
these kernels.

Design choice — RNG: random numbers (uniform for gate decisions, normal
for slab samples, plus log-marginal-of-block decisions) are pre-generated
in Python via numpy's RandomState and passed in as arrays. This keeps
the kernel deterministic given inputs and lets the Python orchestration
layer own all RNG state.

The mutating-in-place style is required for performance: r_rot, beta,
and gamma are shared across blocks within an iteration.
"""

import numpy as np
import numba


@numba.njit(cache=True, fastmath=True)
def gibbs_scan_block_inplace(
    X_rot,          # (n, p) — read only
    block_idx,      # (k_b,) int64 — SNP indices in the block
    r_rot,          # (n,) — mutated
    beta,           # (p,) — mutated
    gamma,          # (p,) bool — mutated
    xtx_diag,       # (p,) — read only
    sigma2,
    sigma_a2,
    log_pi,
    log_one_minus_pi,
    u_gate,         # (k_b,) pre-generated U(0,1)
    z_normal,       # (k_b,) pre-generated N(0,1)
):
    """Per-block per-SNP Gibbs scan (BSLMM idiom).

    For each SNP j in block_idx:
      1. If currently active, add its contribution back into r_rot, zero β/γ.
      2. Compute v, μ, log Bayes factor.
      3. Sample γ_j from Bernoulli(p_in).
      4. If γ_j=1, sample β_j ~ N(μ, v) and subtract from r_rot.
    """
    n = X_rot.shape[0]
    log_2sigma2_sigma_a2 = np.log(sigma2 * sigma_a2)

    for ji in range(block_idx.shape[0]):
        j = block_idx[ji]

        # Add back current SNP j contribution to residual
        if gamma[j]:
            bj = beta[j]
            for i in range(n):
                r_rot[i] += X_rot[i, j] * bj
            gamma[j] = False
            beta[j] = 0.0

        # X_j^T r_rot
        xty = 0.0
        for i in range(n):
            xty += X_rot[i, j] * r_rot[i]

        xtx = xtx_diag[j]
        v_inv = xtx / sigma2 + 1.0 / (sigma2 * sigma_a2)
        v = 1.0 / v_inv
        mu = v * xty / sigma2

        log_bf = 0.5 * np.log(v) - 0.5 * log_2sigma2_sigma_a2 + 0.5 * mu * mu / v
        log_p1 = log_pi + log_bf
        log_p0 = log_one_minus_pi

        # log-sum-exp normaliser
        m = log_p1 if log_p1 > log_p0 else log_p0
        log_norm = m + np.log(np.exp(log_p1 - m) + np.exp(log_p0 - m))
        p_in = np.exp(log_p1 - log_norm)

        if u_gate[ji] < p_in:
            gamma[j] = True
            new_b = mu + np.sqrt(v) * z_normal[ji]
            beta[j] = new_b
            for i in range(n):
                r_rot[i] -= X_rot[i, j] * new_b


@numba.njit(cache=True, fastmath=True)
def block_marginal_z1_loglik(
    X_rot,          # (n, p)
    block_idx,      # (k_b,) int64
    r_minus_b,      # (n,) — residual without block b's contribution
    xtx_diag,       # (p,)
    sigma2,
    sigma_a2,
    log_pi_s,
    log_one_minus_pi_s,
):
    """Compute the marginal log-likelihood under z_b=1 for an bsBSLMM block.

    z_b=1 ⇒ each SNP independently spike-and-slab; per SNP, the
    γ-marginalised contribution is `log(π_s · BF_j + (1 - π_s))`. We add
    these incrementally to the baseline (z=0 likelihood, which the caller
    computes outside).

    Returns: scalar increment to add to log_like_z0 to get log_like_z1.
    """
    n = X_rot.shape[0]
    log_2sigma2_sigma_a2 = np.log(sigma2 * sigma_a2)
    inc_total = 0.0
    for ji in range(block_idx.shape[0]):
        j = block_idx[ji]
        xty = 0.0
        for i in range(n):
            xty += X_rot[i, j] * r_minus_b[i]
        xtx = xtx_diag[j]
        v_inv = xtx / sigma2 + 1.0 / (sigma2 * sigma_a2)
        v = 1.0 / v_inv
        mu = v * xty / sigma2
        log_bf_j = 0.5 * np.log(v) - 0.5 * log_2sigma2_sigma_a2 + 0.5 * mu * mu / v
        a = log_one_minus_pi_s
        b = log_pi_s + log_bf_j
        m = a if a > b else b
        inc_total += m + np.log(np.exp(a - m) + np.exp(b - m))
    return inc_total


@numba.njit(cache=True, fastmath=True)
def gibbs_scan_block_inplace_bayesR(
    X_rot,            # (n, p)
    block_idx,        # (k_b,) int64
    r_rot,            # (n,) — mutated
    beta,             # (p,) — mutated
    gamma,            # (p,) bool — mutated
    c_arr,            # (p,) int64 — mutated; class index in [0, C-1] when γ=1, else 0
    xtx_diag,         # (p,)
    sigma2,
    sigma_a2,
    xi,               # (C,) class scale multipliers
    log_eta,          # (C,) log class weights
    log_pi,
    log_one_minus_pi,
    u_gate,           # (k_b,) U(0,1)
    z_normal,         # (k_b,) N(0,1)
):
    """BayesR-style multi-class slab variant of gibbs_scan_block_inplace.

    Per SNP, sample one of (C+1) options:
        option 0   : γ=0
        option k+1 : γ=1, c=k for k=0..C-1, with prior β ~ N(0, ξ_k σ² σ_a²).

    The k-th log-marginal is the standard Gaussian-slab Bayes factor with
    σ_a² → ξ_k σ_a², and we add log η_k for the class weight.

    Mutates β, γ, c_arr, r_rot in place.
    """
    n = X_rot.shape[0]
    C = xi.shape[0]
    log_sigma2_sigma_a2 = np.log(sigma2 * sigma_a2)

    # Working arrays sized to C — allocated per SNP so Numba is happy
    # with stack-local doubles
    log_p = np.empty(C + 1)

    for ji in range(block_idx.shape[0]):
        j = block_idx[ji]

        # Add back current SNP j contribution
        if gamma[j]:
            bj = beta[j]
            for i in range(n):
                r_rot[i] += X_rot[i, j] * bj
            gamma[j] = False
            beta[j] = 0.0
            c_arr[j] = 0

        xty = 0.0
        for i in range(n):
            xty += X_rot[i, j] * r_rot[i]

        xtx = xtx_diag[j]

        # log p(γ=0)
        log_p[0] = log_one_minus_pi

        # For each class k: compute v_k, μ_k, log marginal_k
        # We'll need (μ_k, v_k) to sample β if class k is chosen, so cache.
        # Use small fixed-size arrays — Numba allocates these on stack.
        mu_arr = np.empty(C)
        v_arr = np.empty(C)
        for k in range(C):
            xi_k = xi[k]
            v_inv = xtx / sigma2 + 1.0 / (sigma2 * sigma_a2 * xi_k)
            v = 1.0 / v_inv
            mu = v * xty / sigma2
            log_marginal_k = (
                0.5 * np.log(v)
                - 0.5 * (log_sigma2_sigma_a2 + np.log(xi_k))
                + 0.5 * mu * mu / v
            )
            log_p[k + 1] = log_pi + log_eta[k] + log_marginal_k
            mu_arr[k] = mu
            v_arr[k] = v

        # log-sum-exp normalise
        m = log_p[0]
        for kk in range(1, C + 1):
            if log_p[kk] > m:
                m = log_p[kk]
        s = 0.0
        for kk in range(C + 1):
            s += np.exp(log_p[kk] - m)
        log_norm = m + np.log(s)

        # Sample category via inverse CDF (numba-safe: no for/else)
        u = u_gate[ji]
        cdf = 0.0
        chosen = C  # fallback if rounding pushes u past the CDF sum
        for kk in range(C + 1):
            cdf += np.exp(log_p[kk] - log_norm)
            if u < cdf:
                chosen = kk
                break

        if chosen == 0:
            # γ_j = 0
            gamma[j] = False
            beta[j] = 0.0
            c_arr[j] = 0
        else:
            k = chosen - 1
            mu_k = mu_arr[k]
            v_k = v_arr[k]
            new_b = mu_k + np.sqrt(v_k) * z_normal[ji]
            gamma[j] = True
            beta[j] = new_b
            c_arr[j] = k
            for i in range(n):
                r_rot[i] -= X_rot[i, j] * new_b


@numba.njit(cache=True, fastmath=True)
def block_marginal_z1_loglik_bayesR(
    X_rot,
    block_idx,
    r_minus_b,
    xtx_diag,
    sigma2,
    sigma_a2,
    xi,               # (C,)
    log_eta,          # (C,)
    log_pi_s,
    log_one_minus_pi_s,
):
    """Marginal log-likelihood under z_b=1 with multi-class slab.

    Per SNP: integrate over both γ and c. Returns log Σ_options of
    log_one_minus_pi_s and log_pi_s + log_eta_k + log_marginal_k.
    """
    n = X_rot.shape[0]
    C = xi.shape[0]
    log_sigma2_sigma_a2 = np.log(sigma2 * sigma_a2)
    inc_total = 0.0
    log_p = np.empty(C + 1)

    for ji in range(block_idx.shape[0]):
        j = block_idx[ji]
        xty = 0.0
        for i in range(n):
            xty += X_rot[i, j] * r_minus_b[i]
        xtx = xtx_diag[j]

        log_p[0] = log_one_minus_pi_s
        for k in range(C):
            xi_k = xi[k]
            v_inv = xtx / sigma2 + 1.0 / (sigma2 * sigma_a2 * xi_k)
            v = 1.0 / v_inv
            mu = v * xty / sigma2
            log_marginal_k = (
                0.5 * np.log(v)
                - 0.5 * (log_sigma2_sigma_a2 + np.log(xi_k))
                + 0.5 * mu * mu / v
            )
            log_p[k + 1] = log_pi_s + log_eta[k] + log_marginal_k

        m = log_p[0]
        for kk in range(1, C + 1):
            if log_p[kk] > m:
                m = log_p[kk]
        s = 0.0
        for kk in range(C + 1):
            s += np.exp(log_p[kk] - m)
        inc_total += m + np.log(s)
    return inc_total


@numba.njit(cache=True, fastmath=True)
def force_block_zero_bayesR(
    X_rot,
    block_idx,
    r_rot,
    beta,
    gamma,
    c_arr,
):
    """Variant of force_block_zero that also resets c_arr to 0."""
    n = X_rot.shape[0]
    for ji in range(block_idx.shape[0]):
        j = block_idx[ji]
        if gamma[j]:
            bj = beta[j]
            for i in range(n):
                r_rot[i] += X_rot[i, j] * bj
            gamma[j] = False
            beta[j] = 0.0
            c_arr[j] = 0


@numba.njit(cache=True, fastmath=True)
def force_block_zero(
    X_rot,          # (n, p)
    block_idx,      # (k_b,) int64
    r_rot,          # (n,) — mutated
    beta,           # (p,) — mutated
    gamma,          # (p,) bool — mutated
):
    """For an inactive block (z_b=0), zero out all γ_j, β_j; restore
    residual by adding back any previously-set contributions."""
    n = X_rot.shape[0]
    for ji in range(block_idx.shape[0]):
        j = block_idx[ji]
        if gamma[j]:
            bj = beta[j]
            for i in range(n):
                r_rot[i] += X_rot[i, j] * bj
            gamma[j] = False
            beta[j] = 0.0


# =========================================================================
# Annotation-informed per-SNP π_s variants (used by bsBSLMM).
#
# The standard kernel above uses scalar log_pi / log_one_minus_pi. The
# annotation-informed variant swaps in per-SNP arrays log_pi_arr[j] /
# log_one_minus_pi_arr[j] indexed by SNP. Everything else is identical;
# kept as separate functions so the scalar-π code path (used by the
# block-only ablation) is unchanged.
# =========================================================================

@numba.njit(cache=True, fastmath=True)
def gibbs_scan_block_inplace_e13(
    X_rot,
    block_idx,
    r_rot,
    beta,
    gamma,
    xtx_diag,
    sigma2,
    sigma_a2,
    log_pi_arr,            # (p,) per-SNP log π_s
    log_one_minus_pi_arr,  # (p,) per-SNP log (1 - π_s)
    u_gate,
    z_normal,
):
    """Annotation-informed variant of gibbs_scan_block_inplace — per-SNP inclusion prior."""
    n = X_rot.shape[0]
    log_2sigma2_sigma_a2 = np.log(sigma2 * sigma_a2)

    for ji in range(block_idx.shape[0]):
        j = block_idx[ji]

        if gamma[j]:
            bj = beta[j]
            for i in range(n):
                r_rot[i] += X_rot[i, j] * bj
            gamma[j] = False
            beta[j] = 0.0

        xty = 0.0
        for i in range(n):
            xty += X_rot[i, j] * r_rot[i]

        xtx = xtx_diag[j]
        v_inv = xtx / sigma2 + 1.0 / (sigma2 * sigma_a2)
        v = 1.0 / v_inv
        mu = v * xty / sigma2

        log_bf = 0.5 * np.log(v) - 0.5 * log_2sigma2_sigma_a2 + 0.5 * mu * mu / v
        log_p1 = log_pi_arr[j] + log_bf
        log_p0 = log_one_minus_pi_arr[j]

        m = log_p1 if log_p1 > log_p0 else log_p0
        log_norm = m + np.log(np.exp(log_p1 - m) + np.exp(log_p0 - m))
        p_in = np.exp(log_p1 - log_norm)

        if u_gate[ji] < p_in:
            gamma[j] = True
            new_b = mu + np.sqrt(v) * z_normal[ji]
            beta[j] = new_b
            for i in range(n):
                r_rot[i] -= X_rot[i, j] * new_b


@numba.njit(cache=True, fastmath=True)
def block_marginal_z1_loglik_e13(
    X_rot,
    block_idx,
    r_minus_b,
    xtx_diag,
    sigma2,
    sigma_a2,
    log_pi_s_arr,             # (p,) per-SNP
    log_one_minus_pi_s_arr,   # (p,) per-SNP
):
    """Annotation-informed variant of block_marginal_z1_loglik — per-SNP inclusion prior."""
    n = X_rot.shape[0]
    log_2sigma2_sigma_a2 = np.log(sigma2 * sigma_a2)
    inc_total = 0.0
    for ji in range(block_idx.shape[0]):
        j = block_idx[ji]
        xty = 0.0
        for i in range(n):
            xty += X_rot[i, j] * r_minus_b[i]
        xtx = xtx_diag[j]
        v_inv = xtx / sigma2 + 1.0 / (sigma2 * sigma_a2)
        v = 1.0 / v_inv
        mu = v * xty / sigma2
        log_bf_j = 0.5 * np.log(v) - 0.5 * log_2sigma2_sigma_a2 + 0.5 * mu * mu / v
        a = log_one_minus_pi_s_arr[j]
        b = log_pi_s_arr[j] + log_bf_j
        m = a if a > b else b
        inc_total += m + np.log(np.exp(a - m) + np.exp(b - m))
    return inc_total
