"""
LD block partitioning and graph Laplacian construction for bsBSLMM.
"""

import numpy as np
from scipy import linalg
from typing import List, Tuple, Dict


def compute_ld_matrix(X: np.ndarray) -> np.ndarray:
    """
    Compute pairwise LD (r²) matrix from genotype dosage.

    Returns float32 — for cis-windows of p ≈ 10–15k SNPs the (p, p) matrix
    dominates peak memory; float32 halves the footprint (1.6 GB → 800 MB
    at p=14k) and roughly doubles speed via cache effects, with numerical
    error vs float64 ≤ 2e-5 (block partition + within-block LD stat are
    bit-identical at our thresholds).

    Args:
        X: (n, p) standardized genotype matrix. Constant columns (zero
           variance within this subset — common after train/val splitting)
           are tolerated: their rows/columns in the output are zeroed.

    Returns:
        R2: (p, p) r² matrix, float32
    """
    # Use direct float32 matmul instead of np.corrcoef (which always
    # upcasts to float64 internally, costing 2x peak memory). Standardize
    # columns inline so callers don't need to pre-standardize.
    Xf = X.astype(np.float32, copy=False)
    n = Xf.shape[0]
    Xc = Xf - Xf.mean(axis=0)
    sd = Xc.std(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        Xn = Xc / np.where(sd > 1e-12, sd, 1.0)
    R = (Xn.T @ Xn) / np.float32(n)
    R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
    return R * R


def partition_blocks(
    positions: np.ndarray,
    R2: np.ndarray,
    r2_thresh: float = 0.1,
    max_block_size: int = 200,
    min_block_size: int = 5,
) -> List[np.ndarray]:
    """
    Partition SNPs into LD blocks using a greedy contiguous approach.

    Walk along sorted positions. Start a new block when:
    - Mean r² between current SNP and block anchor drops below threshold, or
    - Block reaches max_block_size

    Args:
        positions: (p,) sorted SNP positions
        R2: (p, p) r² matrix
        r2_thresh: threshold for mean r² to start new block
        max_block_size: maximum SNPs per block
        min_block_size: minimum SNPs per block (merge small trailing blocks)

    Returns:
        blocks: list of index arrays, each containing SNP indices for one block
    """
    p = len(positions)
    blocks = []
    current_block = [0]

    for j in range(1, p):
        # Mean r² between SNP j and all SNPs in current block
        mean_r2 = R2[j, current_block].mean()

        if mean_r2 < r2_thresh or len(current_block) >= max_block_size:
            blocks.append(np.array(current_block))
            current_block = [j]
        else:
            current_block.append(j)

    # Add last block
    if current_block:
        blocks.append(np.array(current_block))

    # Merge small trailing blocks into previous
    merged = []
    for b in blocks:
        if len(merged) > 0 and len(b) < min_block_size:
            merged[-1] = np.concatenate([merged[-1], b])
        else:
            merged.append(b)

    return merged


def compute_block_laplacian(
    X_block: np.ndarray,
    rho: float = 0.01,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute LD graph Laplacian and its regularized inverse for one block.

    L = D - A, where A_ij = |r_ij| (thresholded), D = diag(sum(A))
    Precision = L + rho * I
    Covariance = (L + rho * I)^{-1}

    Args:
        X_block: (n, |B_b|) genotype sub-matrix for block
        rho: regularization parameter

    Returns:
        L: (|B_b|, |B_b|) graph Laplacian
        cov: (|B_b|, |B_b|) regularized inverse (covariance)
    """
    k = X_block.shape[1]
    if k == 1:
        return np.zeros((1, 1)), np.array([[1.0 / rho]])

    # Correlation-based adjacency. Suppress RuntimeWarnings from constant
    # columns within X_block (a 0/0 in np.corrcoef); we already clean the
    # resulting NaNs below.
    with np.errstate(divide='ignore', invalid='ignore'):
        R = np.corrcoef(X_block.T)
    R = np.nan_to_num(R, nan=0.0, posinf=0.0, neginf=0.0)
    A = np.abs(R)
    np.fill_diagonal(A, 0)

    # Threshold small correlations
    A[A < 0.05] = 0

    # Graph Laplacian
    D = np.diag(A.sum(axis=1))
    L = D - A

    # Regularized inverse
    precision = L + rho * np.eye(k)
    try:
        cho = linalg.cho_factor(precision)
        cov = linalg.cho_solve(cho, np.eye(k))
    except linalg.LinAlgError:
        # Fallback: add more regularization
        cov = np.linalg.inv(precision + 0.1 * np.eye(k))

    return L, cov


def compute_block_annotations(
    positions: np.ndarray,
    block_indices: List[np.ndarray],
    gene_start: int,
    gene_end: int,
    strand: str = '+',
) -> np.ndarray:
    """
    Compute block-level annotation features for block activation prior.

    Features per block:
    - log(block_size)
    - mean distance to TSS (normalized)
    - contains TSS (binary)
    - mean MAF placeholder (requires allele freq data, set to 0 for now)

    Args:
        positions: (p,) SNP positions
        block_indices: list of index arrays
        gene_start, gene_end: gene boundaries (leftmost / rightmost coords)
        strand: '+' or '-'. The TSS used for the per-block distance
            features is ``gene_start`` for ``+`` and ``gene_end`` for ``-``.
            Defaults to ``'+'`` for backward compatibility with callers
            that have not yet been updated.

    Returns:
        annotations: (B, n_features) block annotation matrix
    """
    tss = gene_start if strand != '-' else gene_end
    B = len(block_indices)
    annotations = np.zeros((B, 3))

    for b, idx in enumerate(block_indices):
        block_pos = positions[idx]
        block_size = len(idx)

        # Feature 1: log block size
        annotations[b, 0] = np.log(block_size + 1)

        # Feature 2: mean distance to TSS (log-scaled, normalized by cis-window)
        mean_dist = np.mean(np.abs(block_pos - tss))
        annotations[b, 1] = np.log(mean_dist + 1) / np.log(1e6 + 1)

        # Feature 3: block contains TSS
        annotations[b, 2] = float(block_pos.min() <= tss <= block_pos.max())

    return annotations


def compute_block_dictionary(
    X_block: np.ndarray,
    var_threshold: float = 0.8,
    max_rank: int = 10,
) -> Tuple[np.ndarray, int]:
    """
    Construct an LD-aligned dictionary for one block.

    D_b = [d_0, u_1, ..., u_{r-1}] where:
        d_0 = 1/sqrt(k)  (constant block-level direction)
        u_1,...,u_{r-1}   (top eigenvectors of R_b = X_b^T X_b / n)

    The rank r_b is auto-selected to capture var_threshold of the
    LD variance (cumulative eigenvalue fraction), capped at max_rank.

    Args:
        X_block: (n, k) genotype sub-matrix for block
        var_threshold: fraction of LD variance to capture (default 0.8)
        max_rank: maximum dictionary rank including constant direction

    Returns:
        D_b: (k, r_b) dictionary matrix
        r_b: dictionary rank
    """
    n, k = X_block.shape
    if k == 1:
        return np.ones((1, 1)), 1

    # Local LD matrix
    R_b = X_block.T @ X_block / n

    # Eigendecompose (eigh returns ascending order)
    with np.errstate(divide='ignore', invalid='ignore'):
        eigvals, eigvecs = np.linalg.eigh(R_b)
    eigvals = np.nan_to_num(eigvals, nan=0.0)

    # Descending order
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    eigvecs = eigvecs[:, order]

    # Auto-select rank: capture var_threshold of total variance
    eigvals_pos = np.maximum(eigvals, 0)
    total_var = eigvals_pos.sum()
    if total_var < 1e-12:
        return np.ones((k, 1)) / np.sqrt(k), 1

    cumvar = np.cumsum(eigvals_pos) / total_var
    n_eig = int(np.searchsorted(cumvar, var_threshold)) + 1
    n_eig = min(n_eig, max_rank - 1, k - 1)  # leave room for constant direction
    n_eig = max(n_eig, 1)

    # Build dictionary: constant direction + top eigenvectors
    d0 = np.ones(k) / np.sqrt(k)
    D_b = np.column_stack([d0] + [eigvecs[:, i] for i in range(n_eig)])
    r_b = D_b.shape[1]

    return D_b, r_b


def precompute_block_data(
    X: np.ndarray,
    block_indices: List[np.ndarray],
    rho: float = 0.01,
    compute_dict: bool = False,
    var_threshold: float = 0.8,
    max_rank: int = 10,
) -> List[Dict]:
    """
    Precompute per-block quantities needed for inference.

    Returns list of dicts with:
        X_b: (n, |B_b|) genotype sub-matrix
        XtX_b: (|B_b|, |B_b|) X_b^T X_b
        L_b: graph Laplacian
        cov_b: regularized Laplacian inverse
        size: block size

    If compute_dict=True, also includes:
        D_b: (k_b, r_b) LD-aligned dictionary
        r_b: dictionary rank
        XD_b: (n, r_b) = X_b @ D_b
        XDtXD_b: (r_b, r_b) = XD_b^T @ XD_b
    """
    blocks_data = []
    for idx in block_indices:
        X_b = X[:, idx]
        XtX_b = X_b.T @ X_b
        L_b, cov_b = compute_block_laplacian(X_b, rho)
        entry = {
            'X_b': X_b,
            'XtX_b': XtX_b,
            'L_b': L_b,
            'cov_b': cov_b,
            'size': len(idx),
            'indices': idx,
        }
        if compute_dict:
            D_b, r_b = compute_block_dictionary(X_b, var_threshold, max_rank)
            XD_b = X_b @ D_b
            entry['D_b'] = D_b
            entry['r_b'] = r_b
            entry['XD_b'] = XD_b
            entry['XDtXD_b'] = XD_b.T @ XD_b
        blocks_data.append(entry)
    return blocks_data
