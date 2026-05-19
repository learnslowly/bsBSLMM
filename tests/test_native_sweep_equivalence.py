"""Equivalence test: C++ block-sweep vs Numba reference.

Two checks:
  1. test_one_sweep_strict — single block-Gibbs sweep starting from a
     deterministic state; both paths share the same pre-drawn RNG
     arrays. The outputs (beta, gamma, zeta, r_rot) must match within
     tight tolerance (fastmath in both implementations precludes
     bit-equality, but per-sweep error is small).
  2. test_short_chain_distributional — 200 MCMC iterations from the same
     seed via both bsbslmm_gibbs(use_native=False) and
     bsbslmm_gibbs(use_native=True); chain-summary statistics must match
     within Monte-Carlo tolerance.

Skipped if the .so is not built.
"""

import numpy as np

from bsbslmm._native import HAS_NATIVE

try:
    import pytest
    pytestmark = pytest.mark.skipif(
        not HAS_NATIVE,
        reason="bsbslmm._native_mcmc not built; run scripts/build_native.sh",
    )
except ImportError:  # standalone invocation without pytest
    pass


def _toy_problem(seed=42, n=80, p=120, B=6, k_b=20):
    """Block-LD-like synthetic problem; deterministic given seed."""
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    X = (X - X.mean(0)) / X.std(0)
    # Pick a few true causal SNPs inside the first 2 blocks
    beta_true = np.zeros(p)
    beta_true[[3, 7, 22, 41]] = rng.standard_normal(4) * 0.6
    y = X @ beta_true + rng.standard_normal(n) * 0.5
    block_indices = [
        np.arange(i * k_b, (i + 1) * k_b, dtype=np.int64)
        for i in range(B)
    ]
    a_per_snp = np.abs(np.arange(p) - p / 2) / p  # synthetic TSS-distance feature
    return X, y, block_indices, a_per_snp


def test_one_sweep_strict():
    """One sweep: native and Numba paths consume the same RNG arrays and
    should produce nearly-identical outputs. Tolerance is loose enough to
    absorb fastmath reordering, tight enough to catch real bugs."""
    from bsbslmm._native import native_block_sweep_e13
    from bsbslmm._mcmc_kernel import (
        gibbs_scan_block_inplace_e13,
        block_marginal_z1_loglik_e13,
        force_block_zero,
    )

    X, y, block_indices, a_per_snp = _toy_problem(seed=0)
    n, p = X.shape
    B = len(block_indices)

    # Common deterministic state — both paths start identical.
    rng_state = np.random.default_rng(seed=123)
    beta = rng_state.standard_normal(p) * 0.02
    gamma = np.array([abs(b) > 0.01 for b in beta], dtype=bool)
    beta[~gamma] = 0.0
    zeta = np.zeros(B, dtype=bool)
    sigma2, sigma_a2, pi_block = 0.4, 0.08, 0.35
    eta = -2.0 + (-1.5) * a_per_snp
    log_pi_s = -np.logaddexp(0.0, -eta)
    log_one_minus_pi_s = -np.logaddexp(0.0, eta)

    xtx_diag = np.sum(X ** 2, axis=0)
    block_indices_int64 = [np.asarray(idx, dtype=np.int64) for idx in block_indices]
    block_sizes = np.array([len(idx) for idx in block_indices_int64], dtype=np.int64)
    block_ptr = np.empty(B + 1, dtype=np.int64)
    block_ptr[0] = 0
    np.cumsum(block_sizes, out=block_ptr[1:])
    block_snp_idx = np.concatenate(block_indices_int64).astype(np.int64)
    total_k = int(block_ptr[-1])

    # Pre-drawn RNG arrays (shared between paths)
    rng_draws = np.random.default_rng(seed=777)
    u_block = rng_draws.uniform(size=B)
    u_gate = rng_draws.uniform(size=total_k)
    z_normal = rng_draws.standard_normal(size=total_k)

    # --- Numba path ---
    beta_n = beta.copy()
    gamma_n = gamma.copy()
    zeta_n = zeta.copy()
    g_rot = np.zeros(n)
    X_c = np.ascontiguousarray(X, dtype=np.float64)
    r_rot_n = (y - X_c @ beta_n - g_rot).astype(np.float64)
    log_pi_block = np.log(pi_block)
    log_one_minus_pi_block = np.log1p(-pi_block)

    for b in range(B):
        idx = block_indices_int64[b]
        off = int(block_ptr[b])
        k_b = len(idx)
        r_minus_b = r_rot_n + X_c[:, idx] @ beta_n[idx]
        log_like_z0 = -0.5 * float(r_minus_b @ r_minus_b) / sigma2
        inc = block_marginal_z1_loglik_e13(
            X_c, idx, r_minus_b, xtx_diag, sigma2, sigma_a2,
            log_pi_s, log_one_minus_pi_s,
        )
        log_like_z1 = log_like_z0 + inc
        log_p_z1 = log_pi_block + log_like_z1
        log_p_z0 = log_one_minus_pi_block + log_like_z0
        log_norm = np.logaddexp(log_p_z1, log_p_z0)
        p_block_on = np.exp(log_p_z1 - log_norm)
        new_z = bool(u_block[b] < p_block_on)
        zeta_n[b] = new_z
        if new_z:
            gibbs_scan_block_inplace_e13(
                X_c, idx, r_rot_n, beta_n, gamma_n, xtx_diag,
                sigma2, sigma_a2, log_pi_s, log_one_minus_pi_s,
                u_gate[off:off + k_b], z_normal[off:off + k_b],
            )
        else:
            force_block_zero(X_c, idx, r_rot_n, beta_n, gamma_n)

    # --- Native path ---
    beta_c = beta.copy()
    gamma_c = gamma.copy()
    zeta_c = zeta.copy()
    X_F = np.asfortranarray(X, dtype=np.float64)
    r_rot_c = (y - X_c @ beta_c - g_rot).astype(np.float64)

    native_block_sweep_e13(
        X_F, beta_c, gamma_c, zeta_c, r_rot_c,
        xtx_diag, block_ptr, block_snp_idx,
        log_pi_s, log_one_minus_pi_s,
        sigma2, sigma_a2, pi_block,
        u_block, u_gate, z_normal,
    )

    # --- Compare ---
    assert np.array_equal(zeta_n, zeta_c), \
        f"zeta differs: numba {zeta_n} vs native {zeta_c}"
    assert np.array_equal(gamma_n, gamma_c), \
        f"gamma differs at {np.where(gamma_n != gamma_c)[0]}"
    np.testing.assert_allclose(
        beta_c, beta_n, atol=1e-9, rtol=1e-7,
        err_msg="beta diverges between native and numba sweep",
    )
    np.testing.assert_allclose(
        r_rot_c, r_rot_n, atol=1e-9, rtol=1e-7,
        err_msg="r_rot diverges between native and numba sweep",
    )


def test_short_chain_distributional():
    """200-iter chain via both backends: same seed → identical samples
    expected (both paths share RNG layout). Loose tolerance to absorb
    fastmath accumulation; bit-equal would be too strict over 200 iters."""
    from bsbslmm.bsbslmm_mcmc import bsbslmm_gibbs

    X, y, block_indices, a_per_snp = _toy_problem(seed=0)

    common = dict(
        X=X, y=y, block_indices=block_indices, a_per_snp=a_per_snp,
        n_iter=200, n_burn=50, n_thin=10, seed=42,
        verbose=False,
    )
    result_numba  = bsbslmm_gibbs(**common, use_native=False)
    result_native = bsbslmm_gibbs(**common, use_native=True)

    # Posterior means should match within fastmath drift over 200 iters
    np.testing.assert_allclose(
        result_native['beta_mean'], result_numba['beta_mean'],
        atol=5e-3, rtol=5e-2,
        err_msg="beta_mean differs between native and numba over 200 iters",
    )
    np.testing.assert_allclose(
        result_native['gamma_mean'], result_numba['gamma_mean'],
        atol=0.10,
        err_msg="gamma_mean differs > 0.10 between native and numba",
    )
    np.testing.assert_allclose(
        result_native['zeta_mean'], result_numba['zeta_mean'],
        atol=0.20,
        err_msg="zeta_mean differs > 0.20 between native and numba",
    )

    # Chain-level traces match in mean
    n1 = result_numba['n_active_snps_trace'].mean()
    n2 = result_native['n_active_snps_trace'].mean()
    assert abs(n1 - n2) < max(1.0, 0.10 * n1), \
        f"n_active_snps trace mean drift: numba {n1:.2f} vs native {n2:.2f}"
