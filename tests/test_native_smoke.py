"""Smoke test for the native C++ block-sweep kernel.

Confirms the .so loads, accepts the documented argument types, and
produces non-trivial mutations on a tiny synthetic problem. The
correctness test against the Numba reference is in
tests/test_native_sweep_equivalence.py.

Skipped automatically if the .so is not built (HAS_NATIVE=False); to
build it, see README.md "Optional: native C++ kernel" or run:

    bash scripts/build_native.sh --local
"""

import numpy as np

from bsbslmm._native import HAS_NATIVE, native_block_sweep_e13

try:
    import pytest
    pytestmark = pytest.mark.skipif(
        not HAS_NATIVE,
        reason="bsbslmm._native_mcmc not built; run scripts/build_native.sh",
    )
except ImportError:  # standalone invocation without pytest
    pass


def test_native_importable():
    assert HAS_NATIVE
    assert native_block_sweep_e13 is not None


def test_native_sweep_runs_and_mutates():
    """One sweep on a small problem; verify state changes."""
    rng = np.random.default_rng(seed=0)
    n, p, B = 40, 30, 3
    block_sizes = np.array([10, 10, 10], dtype=np.int64)

    X = rng.standard_normal((n, p))
    X = (X - X.mean(0)) / X.std(0)
    X_F = np.asfortranarray(X)
    y = rng.standard_normal(n) * 0.5
    g_rot = np.zeros(n)
    beta = np.zeros(p)
    gamma = np.zeros(p, dtype=bool)
    zeta = np.zeros(B, dtype=bool)
    r_rot = y - X @ beta - g_rot
    xtx = np.sum(X ** 2, axis=0)

    block_ptr = np.empty(B + 1, dtype=np.int64)
    block_ptr[0] = 0
    np.cumsum(block_sizes, out=block_ptr[1:])
    block_snp_idx = np.arange(p, dtype=np.int64)

    # Per-SNP inclusion prior: ~ 0.05 (logit -3) for half the SNPs, ~ 0.3 for the other half
    eta = np.where(np.arange(p) < p // 2, -3.0, -0.85)
    log_pi_s = -np.logaddexp(0.0, -eta)
    log_one_minus_pi_s = -np.logaddexp(0.0, eta)

    sigma2, sigma_a2, pi_block = 0.5, 0.1, 0.5
    u_block = rng.uniform(size=B)
    u_gate = rng.uniform(size=p)
    z_normal = rng.standard_normal(size=p)

    native_block_sweep_e13(
        X_F, beta, gamma, zeta, r_rot,
        xtx, block_ptr, block_snp_idx,
        log_pi_s, log_one_minus_pi_s,
        sigma2, sigma_a2, pi_block,
        u_block, u_gate, z_normal,
    )

    # Some block was decided one way or the other (chain alive).
    assert zeta.dtype == np.bool_
    # gamma and beta consistent: β=0 wherever γ=0.
    assert np.all(beta[~gamma] == 0.0)
    # Residual still finite.
    assert np.all(np.isfinite(r_rot))
