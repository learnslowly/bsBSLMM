"""
GEMMA BSLMM wrapper.

Fits Zhou 2013 BSLMM (spike-and-slab sparse effects + polygenic BLUP
background) by shelling out to the GEMMA binary.  Designed to slot into
the same per-gene train/test pipeline used by bsBSLMM: callers hand in a
standardized (n × p) design matrix and a standardized length-n phenotype;
``fit_bslmm`` returns a length-p vector of per-SNP effects suitable for
prediction via ``y_hat = X_new @ beta``.

The per-SNP effect returned is the standard BSLMM prediction weight:
    beta_i = alpha_i + gamma_i * beta_i
where ``alpha`` is the polygenic (BLUP) contribution, ``gamma`` is the
posterior inclusion probability of the sparse component, and ``beta`` is
the posterior mean sparse effect when included.  This is the per-SNP
quantity that maps cleanly onto new individuals without needing the
original training kinship (the polygenic random effect itself is
individual-specific and does not transfer).

The caller is responsible for setting up a clean per-fit working
directory; GEMMA writes outputs relative to the current working
directory under ``./output/``, and concurrent GEMMA invocations in the
same cwd will clobber each other.
"""

from __future__ import annotations

import gzip
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from typing import Optional

import numpy as np


# Default GEMMA binary location.  Can be overridden per-call or via the
# GEMMA_BIN environment variable so a caller can point at a conda env.
_DEFAULT_GEMMA_BIN = os.environ.get('GEMMA_BIN', 'gemma')


@dataclass
class BSLMMResult:
    """Container for a single BSLMM fit."""
    beta: np.ndarray          # per-SNP prediction weight (length p)
    alpha: np.ndarray         # polygenic component (length p)
    sparse_beta: np.ndarray   # sparse-effect posterior mean (length p)
    gamma: np.ndarray         # posterior inclusion probability (length p)
    pve: Optional[float]      # proportion of variance explained (hyp posterior mean)
    pge: Optional[float]      # prop. of genetic var explained by sparse component
    n_snps: int
    n_samples: int
    runtime_sec: float
    work_dir: Optional[str] = None


# -------------------------------------------------------------------- I/O


def _write_bimbam_geno(X: np.ndarray, path: str) -> None:
    """Write genotype matrix in BIMBAM mean-genotype format.

    One SNP per line: ``rs_id, A, B, sample1_dosage, ..., sampleN_dosage``.
    Sample order in the file defines the implicit sample index; GEMMA
    joins against the phenotype file by row order, not by ID.  We use
    ``rs<j>`` as the per-SNP ID (j = 0-based SNP index) so the output
    ``param.txt`` rows map back to column indices of ``X``.
    """
    n, p = X.shape
    open_fn = gzip.open if path.endswith('.gz') else open
    with open_fn(path, 'wt') as f:
        # Cast column once to save per-row formatting overhead.
        for j in range(p):
            col = X[:, j]
            f.write(f'rs{j}, A, B, ')
            f.write(', '.join(f'{v:.6g}' for v in col))
            f.write('\n')


def _write_pheno(y: np.ndarray, path: str) -> None:
    """Write phenotype in GEMMA format (one value per line, NA for missing)."""
    with open(path, 'w') as f:
        for v in y:
            if np.isnan(v):
                f.write('NA\n')
            else:
                f.write(f'{v:.6g}\n')


def _parse_param_txt(path: str, p: int) -> tuple:
    """Parse GEMMA BSLMM output.param.txt into (alpha, sparse_beta, gamma)."""
    alpha = np.zeros(p, dtype=np.float64)
    sparse = np.zeros(p, dtype=np.float64)
    gamma = np.zeros(p, dtype=np.float64)

    with open(path) as f:
        header = f.readline().strip().split('\t')
        # header: chr rs ps n_miss alpha beta gamma
        idx_rs    = header.index('rs')
        idx_alpha = header.index('alpha')
        idx_beta  = header.index('beta')
        idx_gamma = header.index('gamma')

        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 7:
                continue
            rs = parts[idx_rs]
            if not rs.startswith('rs'):
                continue
            try:
                j = int(rs[2:])
            except ValueError:
                continue
            if j < 0 or j >= p:
                continue
            alpha[j]  = float(parts[idx_alpha])
            sparse[j] = float(parts[idx_beta])
            gamma[j]  = float(parts[idx_gamma])

    return alpha, sparse, gamma


def _parse_hyp_txt(path: str) -> tuple[Optional[float], Optional[float]]:
    """Mean pve and pge from BSLMM hyperparameter posterior samples."""
    try:
        data = np.loadtxt(path, skiprows=1, usecols=(0, 1))
    except Exception:
        return None, None
    if data.ndim != 2 or data.shape[0] == 0:
        return None, None
    return float(data[:, 0].mean()), float(data[:, 1].mean())


# -------------------------------------------------------------- GEMMA calls


def _run(cmd: list, cwd: str, timeout: Optional[float] = None) -> subprocess.CompletedProcess:
    """Run a subprocess and raise with captured output on failure."""
    try:
        res = subprocess.run(
            cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired as e:
        raise RuntimeError(
            f"GEMMA timed out after {timeout}s: {' '.join(cmd)}"
        ) from e
    if res.returncode != 0:
        tail = (res.stdout or '') + (res.stderr or '')
        raise RuntimeError(
            f"GEMMA failed ({' '.join(cmd)}): rc={res.returncode}\n"
            f"{tail[-2000:]}"
        )
    return res


# -------------------------------------------------------------------- main


def fit_bslmm(
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_burn: int = 10_000,
    n_sample: int = 100_000,
    bslmm_mode: int = 1,
    gemma_binary: str = _DEFAULT_GEMMA_BIN,
    seed: int = 42,
    work_dir: Optional[str] = None,
    keep_work_dir: bool = False,
    timeout: Optional[float] = None,
) -> BSLMMResult:
    """Fit BSLMM via GEMMA and return per-SNP prediction weights.

    Parameters
    ----------
    X : (n, p) array
        Genotype design matrix.  Expected to be mean-centered /
        standardized, consistent with how the test set will be preprocessed.
    y : (n,) array
        Standardized phenotype.
    n_burn, n_sample : int
        MCMC burn-in and sampling iterations.  Defaults give a reasonable
        trade-off for prediction-oriented use; increase for tighter
        posteriors on hyperparameters.
    bslmm_mode : int
        ``1`` = standard BSLMM (point-normal sparse + polygenic BLUP).
        ``2`` = BVSR only (no polygenic term).  ``3`` = linear mixed
        model BLUP only.  Use ``1`` for benchmark comparisons.
    gemma_binary : str
        Path or name of the GEMMA executable.
    seed : int
        Random seed passed to GEMMA (``-seed``).
    work_dir : str or None
        Per-fit working directory.  Created if ``None``.  GEMMA writes
        outputs to ``work_dir/output/``.
    keep_work_dir : bool
        If ``True``, leave the working directory in place after the fit
        (useful for debugging / retaining MCMC trace files).
    timeout : float or None
        Per-GEMMA-invocation wall-clock limit, in seconds.

    Returns
    -------
    BSLMMResult with ``beta = alpha + gamma * sparse_beta``, along with
    the decomposed components for downstream reporting.
    """
    import time

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).ravel()
    n, p = X.shape
    if y.shape[0] != n:
        raise ValueError(f"X/y size mismatch: X has n={n}, y has n={y.shape[0]}")

    created_workdir = False
    if work_dir is None:
        work_dir = tempfile.mkdtemp(prefix='bslmm_')
        created_workdir = True
    else:
        os.makedirs(work_dir, exist_ok=True)

    t0 = time.time()
    try:
        geno_path  = os.path.join(work_dir, 'geno.bimbam.gz')
        pheno_path = os.path.join(work_dir, 'pheno.txt')

        _write_bimbam_geno(X, geno_path)
        _write_pheno(y, pheno_path)

        # Step 1: compute centered kinship matrix.
        # -gk 1 -> centered; -notsnp bypasses {0,1,2} SNP QC for
        # standardized dosage; -maf 0 / -r2 1.0 / -hwe 0 disable filters.
        _run(
            [
                gemma_binary,
                '-g', geno_path,
                '-p', pheno_path,
                '-gk', '1',
                '-o', 'kin',
                '-notsnp',
                '-maf', '0',
                '-r2', '1.0',
                '-hwe', '0',
            ],
            cwd=work_dir, timeout=timeout,
        )
        kin_path = os.path.join(work_dir, 'output', 'kin.cXX.txt')
        if not os.path.exists(kin_path):
            raise RuntimeError(f"Kinship file not produced at {kin_path}")

        # Step 2: fit BSLMM.
        _run(
            [
                gemma_binary,
                '-g', geno_path,
                '-p', pheno_path,
                '-k', kin_path,
                '-bslmm', str(bslmm_mode),
                '-w', str(n_burn),
                '-s', str(n_sample),
                '-seed', str(seed),
                '-o', 'bslmm',
                '-notsnp',
                '-maf', '0',
                '-r2', '1.0',
                '-hwe', '0',
            ],
            cwd=work_dir, timeout=timeout,
        )

        param_path = os.path.join(work_dir, 'output', 'bslmm.param.txt')
        hyp_path   = os.path.join(work_dir, 'output', 'bslmm.hyp.txt')
        if not os.path.exists(param_path):
            raise RuntimeError(f"BSLMM param.txt not produced at {param_path}")

        alpha, sparse_beta, gamma = _parse_param_txt(param_path, p)
        pve, pge = _parse_hyp_txt(hyp_path) if os.path.exists(hyp_path) else (None, None)

        # Per-SNP prediction weight: polygenic + sparse * inclusion prob.
        beta = alpha + gamma * sparse_beta

        runtime = time.time() - t0

        return BSLMMResult(
            beta=beta,
            alpha=alpha,
            sparse_beta=sparse_beta,
            gamma=gamma,
            pve=pve,
            pge=pge,
            n_snps=p,
            n_samples=n,
            runtime_sec=runtime,
            work_dir=work_dir if keep_work_dir else None,
        )
    finally:
        if created_workdir and not keep_work_dir:
            shutil.rmtree(work_dir, ignore_errors=True)
