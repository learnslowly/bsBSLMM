#!/usr/bin/env python3
"""Fair-speed benchmark per §2.11 of the manuscript.

Times per-gene full-fit wall for each method under the protocol:
    - single-thread BLAS (env vars enforced before numpy import)
    - one warmup gene per method (discarded)
    - 3 seeds per gene per method, median reported
    - same standardised X, y across methods
    - frozen default hyperparameters per method
    - matched MCMC schedule for MCMC methods

Outputs a long-form CSV with columns:
    method, gene_id, p, n_blocks, n, seed, fit_time_s
"""
# Single-thread BLAS — must be set before numpy import
import os
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
          'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[k] = '1'

import argparse, json, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd

from bsbslmm.bsbslmm_mcmc            import bsbslmm_gibbs
from bsbslmm.bsbslmm_block_only_mcmc import bsbslmm_block_only_gibbs
from bsbslmm.bslmm_mcmc              import bslmm_gibbs
from bsbslmm.blocks                  import compute_ld_matrix, partition_blocks
from bsbslmm.paths                   import gene_data_dir, gene_list_file


def standardize(M):
    M = M - M.mean(axis=0)
    sd = M.std(axis=0); sd[sd < 1e-10] = 1.0
    return M / sd


def _build_blocks(X, positions, r2_thresh=0.1, max_block_size=200, min_block_size=5):
    R2 = compute_ld_matrix(X)
    return partition_blocks(positions, R2, r2_thresh, max_block_size, min_block_size)


def _tss_dist_feature(positions, gene_start, scale=1e6):
    return np.abs(positions.astype(np.float64) - float(gene_start)) / float(scale)


def _time_lasso(X, y, seed):
    from sklearn.linear_model import LassoCV
    t0 = time.time()
    LassoCV(cv=5, n_jobs=1, random_state=seed, max_iter=5000).fit(X, y)
    return time.time() - t0


def _time_blup(X, y, seed):
    """REML-fit ridge regression. Timer covers the full per-gene cost:
    GRM construction, eigendecomposition + rotation, and the 1-D REML
    optimisation. The earlier version of this function started the timer
    only at the REML step, omitting the O(n²p) + O(n³) precomputation
    that every BLUP fit pays — producing an artificially fast 0.7 ms
    figure that did not reflect the true wall-clock cost."""
    from scipy.optimize import minimize_scalar
    t0 = time.time()
    n, p = X.shape
    K = X @ X.T / p
    eigvals, eigvecs = np.linalg.eigh(K)
    eigvals = np.maximum(eigvals, 0.0)
    y_rot = eigvecs.T @ y
    safe = np.maximum(eigvals, 1e-12)
    def neg_ll(h2):
        s = h2 / max(1.0 - h2, 1e-6) / max(np.mean(safe), 1e-12)
        d = 1.0 + s * safe
        sigma2 = float(np.sum(y_rot * y_rot / d) / n)
        if sigma2 <= 1e-12:
            return 1e18
        return 0.5 * (n * np.log(sigma2) + float(np.sum(np.log(d))) + n)
    minimize_scalar(neg_ll, bounds=(1e-3, 0.95), method='bounded',
                    options={'xatol': 1e-4})
    return time.time() - t0


def _time_bslmm(X, y, seed):
    """Vanilla BSLMM (matched-MCMC schedule)."""
    t0 = time.time()
    bslmm_gibbs(X, y, n_iter=5000, n_burn=2500, n_thin=25, seed=seed,
                verbose=False)
    return time.time() - t0


def _time_block_only(X, y, blocks, seed):
    """bsBSLMM ablation: block layer, scalar π_s."""
    t0 = time.time()
    bsbslmm_block_only_gibbs(X, y, blocks, n_iter=5000, n_burn=2500, n_thin=25,
                 seed=seed, verbose=False)
    return time.time() - t0


def _time_bsbslmm(X, y, blocks, a_per_snp, seed):
    """Full bsBSLMM (block + TSS-aware π_s) — Numba block sweep."""
    t0 = time.time()
    bsbslmm_gibbs(X, y, blocks, a_per_snp,
                     n_iter=5000, n_burn=2500, n_thin=25,
                     seed=seed, verbose=False, use_native=False)
    return time.time() - t0


def _time_bsbslmm_native(X, y, blocks, a_per_snp, seed):
    """Full bsBSLMM with the C++ block sweep (use_native=True)."""
    t0 = time.time()
    bsbslmm_gibbs(X, y, blocks, a_per_snp,
                     n_iter=5000, n_burn=2500, n_thin=25,
                     seed=seed, verbose=False, use_native=True)
    return time.time() - t0


def _find_gene_dir(data_dir, gid):
    for c in range(1, 23):
        d = os.path.join(data_dir, f'chr{c}', gid)
        if os.path.isdir(d):
            return d, c
    return None, None


def _gene_size(data_dir, gid):
    d, c = _find_gene_dir(data_dir, gid)
    if d is None:
        return None
    info_path = os.path.join(d, 'gene_info.json')
    try:
        info = json.load(open(info_path))
        return int(info.get('p')), c
    except Exception:
        try:
            npz = np.load(os.path.join(d, 'gene_data.npz'), allow_pickle=True)
            return int(npz['X'].shape[1]), c
        except Exception:
            return None


def _select_genes(all_genes, data_dir, n_genes, mode):
    if mode == 'first':
        return all_genes[:n_genes]
    if mode != 'p_quantile':
        raise ValueError(f'unknown gene selection mode: {mode}')

    rows = []
    for gid in all_genes:
        item = _gene_size(data_dir, gid)
        if item is None:
            continue
        p, chrom = item
        rows.append((gid, p, chrom))
    if not rows:
        return []

    rows = sorted(rows, key=lambda x: (x[1], x[0]))
    if n_genes >= len(rows):
        selected = rows
    else:
        idx = np.rint(np.linspace(0, len(rows) - 1, n_genes)).astype(int)
        # np.rint can duplicate indices for small panels; preserve order and
        # fill any gaps by walking the sorted list.
        seen = set()
        selected = []
        for i in idx:
            if int(i) not in seen:
                selected.append(rows[int(i)])
                seen.add(int(i))
        if len(selected) < n_genes:
            for i, row in enumerate(rows):
                if i not in seen:
                    selected.append(row)
                    seen.add(i)
                    if len(selected) == n_genes:
                        break
        selected = sorted(selected, key=lambda x: (x[1], x[0]))

    print('Selected genes by cis-SNP count:', flush=True)
    for gid, p, chrom in selected:
        print(f'  chr{chrom:<2} {gid:<22} p={p}', flush=True)
    return [gid for gid, _, _ in selected]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gene_list', required=True)
    ap.add_argument('--data_dir', default='data/real_G')
    ap.add_argument('--n_genes', type=int, default=50,
                    help='number of genes to time')
    ap.add_argument('--gene_selection', choices=['p_quantile', 'first'],
                    default='p_quantile',
                    help='select genes evenly across cis-SNP count by default')
    ap.add_argument('--n_seeds', type=int, default=3)
    ap.add_argument('--methods', default='lasso,blup,bslmm,bsbslmm_block_only,bsbslmm,bsbslmm_native',
                    help='comma-separated method names')
    ap.add_argument('--out_csv', required=True)
    ap.add_argument('--warmup', action='store_true', default=True,
                    help='run one warmup gene per method (discarded)')
    args = ap.parse_args()

    methods = [m.strip() for m in args.methods.split(',') if m.strip()]
    with open(args.gene_list) as f:
        all_genes = [l.strip() for l in f if l.strip()]
    genes = _select_genes(all_genes, args.data_dir, args.n_genes,
                          args.gene_selection)
    print(f'Timing {len(methods)} methods × {len(genes)} genes × '
          f'{args.n_seeds} seeds = {len(methods)*len(genes)*args.n_seeds} fits',
          flush=True)
    print(f'Gene selection: {args.gene_selection}', flush=True)
    print(f'Methods: {methods}', flush=True)
    print(f'Single-thread BLAS: OMP_NUM_THREADS={os.environ.get("OMP_NUM_THREADS")}',
          flush=True)

    # Pre-load gene data once
    gene_data = {}
    for gid in genes:
        d, c = _find_gene_dir(args.data_dir, gid)
        if d is None:
            print(f'  skip {gid}: not found', flush=True); continue
        npz = np.load(os.path.join(d, 'gene_data.npz'), allow_pickle=True)
        X = standardize(npz['X'])
        y = npz['y']; y = (y - y.mean()) / max(y.std(), 1e-10)
        positions = npz['positions']
        info_path = os.path.join(d, 'gene_info.json')
        gene_start = json.load(open(info_path))['gene_start']
        blocks = _build_blocks(X, positions)
        a = _tss_dist_feature(positions, gene_start)
        gene_data[gid] = (X, y, blocks, a, positions, gene_start, c)
    print(f'Loaded {len(gene_data)} genes\n', flush=True)

    rows = []

    # Method-name comparisons must match the lowercase ``--methods`` default
    # (``bsbslmm_block_only`` / ``bsbslmm``) — matched the camelcase ``bsBSLMM``
    # tokens before, so bsBSLMM rows were silently never produced.
    # Warmup loop — JIT compilation, BLAS first-call, etc.
    if args.warmup and gene_data:
        print('=== Warmup (timings discarded) ===', flush=True)
        warmup_gid = list(gene_data.keys())[0]
        X, y, blocks, a, _, _, c = gene_data[warmup_gid]
        for m in methods:
            try:
                if m == 'lasso':  _time_lasso(X, y, 0)
                elif m == 'blup': _time_blup(X, y, 0)
                elif m == 'bslmm': _time_bslmm(X, y, 0)
                elif m == 'bsbslmm_block_only':  _time_block_only(X, y, blocks, 0)
                elif m == 'bsbslmm':  _time_bsbslmm(X, y, blocks, a, 0)
                elif m == 'bsbslmm_native':  _time_bsbslmm_native(X, y, blocks, a, 0)
                print(f'  warmup {m}: ok', flush=True)
            except Exception as e:
                print(f'  warmup {m}: FAILED ({type(e).__name__}: {e})', flush=True)

    # Timing loop
    print('\n=== Timing ===', flush=True)
    for gid, (X, y, blocks, a, positions, gene_start, chrom) in gene_data.items():
        n, p = X.shape
        nb = len(blocks)
        for m in methods:
            for seed in range(args.n_seeds):
                try:
                    if m == 'lasso':  t = _time_lasso(X, y, seed)
                    elif m == 'blup': t = _time_blup(X, y, seed)
                    elif m == 'bslmm': t = _time_bslmm(X, y, seed)
                    elif m == 'bsbslmm_block_only':  t = _time_block_only(X, y, blocks, seed)
                    elif m == 'bsbslmm':  t = _time_bsbslmm(X, y, blocks, a, seed)
                    elif m == 'bsbslmm_native':  t = _time_bsbslmm_native(X, y, blocks, a, seed)
                    else:
                        print(f'  unknown method {m}', flush=True); continue
                    rows.append(dict(method=m, gene_id=gid, chrom=chrom,
                                     p=p, n_blocks=nb, n=n, seed=seed,
                                     fit_time_s=t))
                except Exception as e:
                    print(f'  {m} {gid} seed{seed}: FAILED ({type(e).__name__}: {e})',
                          flush=True)
            # checkpoint after each method
            sub = [r for r in rows if r['gene_id'] == gid and r['method'] == m]
            if sub:
                med = float(np.median([r['fit_time_s'] for r in sub]))
                print(f'  {gid:<22} p={p:<6} {m:<6} median={med:6.2f}s '
                      f'(n={len(sub)} seeds)', flush=True)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out_csv) or '.', exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f'\nWrote {args.out_csv}: {len(df)} rows', flush=True)

    # Quick aggregated summary
    if len(df) > 0:
        print('\n=== Per-method median full-fit wall (s) ===', flush=True)
        agg = df.groupby('method')['fit_time_s'].agg(['median', 'mean', 'std', 'count'])
        print(agg.to_string(), flush=True)


if __name__ == '__main__':
    main()
