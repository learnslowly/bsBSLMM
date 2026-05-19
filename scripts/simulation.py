#!/usr/bin/env python3
"""Semi-synthetic simulation aligned with bsBSLMM's generative model.

For each chr20 gene, the real standardised genotype X is reused; phenotype y
is generated from bsBSLMM's hierarchical sparse + polygenic model:

    z_b ~ Bernoulli(π_block),
    γ_j | z_{b(j)} = 1 ~ Bernoulli(π_{s,j}),  π_{s,j} = σ(α + β_coef · |pos_j − TSS|/1Mbp),
    β_j | γ_j = 1 ~ N(0, σ²σ_a²),  β_j | γ_j = 0 = 0,
    g ~ N(0, σ²σ_b² K),
    y = X β + g + ε,  ε ~ N(0, σ² I).

Three SNR scenarios vary the partition of total variance into sparse-cis vs polygenic vs noise:
    sparse_low_snr   : 30% sparse-cis, 30% polygenic, 40% noise
    sparse_high_snr  : 50% sparse-cis, 20% polygenic, 30% noise
    polygenic_dominant: 10% sparse-cis, 60% polygenic, 30% noise

For each (gene, scenario) we record:
    - true active SNP set (γ_true), true β_true, true (α, β_coef)
    - fit each method (5-fold CV r̄, full-data β̂, β-vs-truth correlation)

Output: results/benchmark_G/analysis_simulation/sim_long.csv
"""
import os
for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
          'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ.setdefault(k, '1')

import argparse, json, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.model_selection import KFold
from sklearn.linear_model import LassoCV

from bsbslmm.bsbslmm_mcmc import bsbslmm_gibbs, predict_bsbslmm
from bsbslmm.bsbslmm_block_only_mcmc import bsbslmm_block_only_gibbs
from bsbslmm.bslmm_mcmc import bslmm_gibbs, predict_bslmm
from bsbslmm.blocks import compute_ld_matrix, partition_blocks


SCENARIOS = {
    'sparse_high_snr':   dict(prop_sparse=0.50, prop_poly=0.20),
    'sparse_low_snr':    dict(prop_sparse=0.30, prop_poly=0.30),
    'polygenic_dominant':dict(prop_sparse=0.10, prop_poly=0.60),
}


def standardize(M):
    M = M - M.mean(axis=0)
    sd = M.std(axis=0); sd[sd < 1e-10] = 1.0
    return M / sd


def _build_blocks(X, positions, r2_thresh=0.1, max_block_size=200, min_block_size=5):
    R2 = compute_ld_matrix(X)
    return partition_blocks(positions, R2, r2_thresh, max_block_size, min_block_size)


def _tss(positions, gene_start, scale=1e6):
    return np.abs(positions.astype(np.float64) - float(gene_start)) / float(scale)


def simulate_gene(X, positions, gene_start, scenario, seed,
                  alpha_true=-3.0, beta_coef_true=-2.5, pi_block=0.3):
    """Generate one synthetic phenotype from bsBSLMM's generative model."""
    rng = np.random.RandomState(seed)
    n, p = X.shape
    a_per_snp = _tss(positions, gene_start)
    blocks = _build_blocks(X, positions)
    nB = len(blocks)

    # Layer 1: block activation
    z = rng.binomial(1, pi_block, size=nB).astype(bool)
    # Layer 2: per-SNP inclusion
    eta = alpha_true + beta_coef_true * a_per_snp
    pi_s = 1.0 / (1.0 + np.exp(-np.clip(eta, -30, 30)))
    gamma = np.zeros(p, dtype=bool)
    for b, idx in enumerate(blocks):
        if z[b]:
            gamma[idx] = rng.binomial(1, pi_s[idx]).astype(bool)
    # Layer 3: slab on active effects
    sigma_a2 = 1.0   # arbitrary, rescaled by SNR below
    beta_true = np.zeros(p)
    if gamma.any():
        beta_true[gamma] = rng.standard_normal(int(gamma.sum())) * np.sqrt(sigma_a2)

    # Polygenic g ~ N(0, σ_g² K),  K = (1/p) X X^T
    K = X @ X.T / p
    eigvals, eigvecs = np.linalg.eigh(K)
    eigvals = np.maximum(eigvals, 0.0)
    sigma_g2 = 1.0
    g = eigvecs @ (np.sqrt(np.maximum(sigma_g2 * eigvals, 0.0))
                   * rng.standard_normal(n))

    # Compose y at the requested variance partition
    Xb = X @ beta_true
    var_sparse = float(np.var(Xb))
    var_poly   = float(np.var(g))
    eps        = rng.standard_normal(n)

    cfg = SCENARIOS[scenario]
    p_s, p_g = cfg['prop_sparse'], cfg['prop_poly']
    p_e = 1.0 - p_s - p_g
    if var_sparse < 1e-10:                # no active SNPs
        Xb_scaled = np.zeros_like(Xb)
        # rebalance the missing sparse mass into polygenic
        p_g = p_g + p_s
        p_s = 0.0
    else:
        Xb_scaled = Xb * np.sqrt(p_s / max(var_sparse, 1e-10))
    g_scaled  = g  * np.sqrt(p_g / max(var_poly, 1e-10))
    eps_scaled = eps * np.sqrt(p_e)
    y = Xb_scaled + g_scaled + eps_scaled
    y = (y - y.mean()) / max(y.std(), 1e-10)
    # rescale beta_true to match the realised sparse-component scale
    if var_sparse > 1e-10:
        beta_scale = np.sqrt(p_s / max(var_sparse, 1e-10))
        beta_true_scaled = beta_true * beta_scale
    else:
        beta_true_scaled = beta_true
    # also rescale by 1/y_std to live in y's standardised scale
    y_std = float(np.std(Xb_scaled + g_scaled + eps_scaled))
    if y_std > 1e-10:
        beta_true_scaled = beta_true_scaled / y_std
    return y, beta_true_scaled, gamma, z, blocks, a_per_snp


def cv_r(X, y, fit_fn, seed=42):
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    rs = []
    for tr, va in kf.split(X):
        Xt, yt = X[tr], y[tr]; Xv, yv = X[va], y[va]
        ypred, _ = fit_fn(Xt, yt, Xv)
        if np.std(ypred) > 1e-10:
            rs.append(float(pearsonr(yv, ypred)[0]))
        else:
            rs.append(0.0)
    return float(np.mean(rs))


def fit_lasso(Xt, yt, Xv):
    m = LassoCV(cv=5, n_jobs=1, random_state=42, max_iter=5000).fit(Xt, yt)
    return Xv @ m.coef_, m.coef_

def fit_blup(Xt, yt, Xv):
    n, p = Xt.shape
    K = Xt @ Xt.T / p
    eigvals, eigvecs = np.linalg.eigh(K); eigvals = np.maximum(eigvals, 0.0)
    y_rot = eigvecs.T @ yt
    safe = np.maximum(eigvals, 1e-12)
    from scipy.optimize import minimize_scalar
    def neg_ll(h2):
        s = h2 / max(1.0 - h2, 1e-6) / max(np.mean(safe), 1e-12)
        d = 1.0 + s * safe
        s2 = float(np.sum(y_rot*y_rot/d) / n)
        if s2 <= 1e-12: return 1e18
        return 0.5 * (n*np.log(s2) + float(np.sum(np.log(d))) + n)
    h2 = float(minimize_scalar(neg_ll, bounds=(1e-3, 0.95), method='bounded',
                               options={'xatol': 1e-4}).x)
    s = h2 / max(1.0 - h2, 1e-6) / max(np.mean(safe), 1e-12)
    d = 1.0 + s * safe
    s2 = float(np.sum(y_rot*y_rot/d)/n)
    sigma_g2 = s2 * s
    Cinv_y = eigvecs @ ((eigvecs.T @ yt) / (s2 + sigma_g2 * eigvals))
    K_test = Xv @ Xt.T / p
    return sigma_g2 * (K_test @ Cinv_y), np.zeros(p)  # BLUP has no per-SNP β

def fit_bslmm(Xt, yt, Xv):
    res = bslmm_gibbs(Xt, yt, n_iter=1500, n_burn=300, n_thin=12, seed=42, verbose=False)
    pred = predict_bslmm(Xv, Xt, yt, res)
    return pred, res['beta_mean']

def fit_block_only(Xt, yt, Xv, blocks):
    res = bsbslmm_block_only_gibbs(Xt, yt, blocks, n_iter=1500, n_burn=300, n_thin=12,
                                   seed=42, verbose=False)
    pred = predict_bslmm(Xv, Xt, yt, res)
    return pred, res['beta_mean']

def fit_bsbslmm(Xt, yt, Xv, blocks, a):
    res = bsbslmm_gibbs(Xt, yt, blocks, a, n_iter=1500, n_burn=300, n_thin=12,
                       seed=42, verbose=False)
    pred = predict_bsbslmm(Xv, Xt, yt, res)
    return pred, res['beta_mean']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gene_list', required=True)
    ap.add_argument('--n_genes', type=int, default=40)
    ap.add_argument('--data_dir', default='data/real_G')
    ap.add_argument('--scenarios', default='sparse_high_snr,sparse_low_snr,polygenic_dominant')
    ap.add_argument('--out_csv', required=True)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--start_idx', type=int, default=1,
                    help='1-indexed inclusive (gene,scenario) pair start')
    ap.add_argument('--end_idx', type=int, default=10**9,
                    help='1-indexed inclusive (gene,scenario) pair end')
    args = ap.parse_args()

    with open(args.gene_list) as f:
        all_genes = [l.strip() for l in f if l.strip()]
    genes = all_genes[:args.n_genes]
    scenarios = [s.strip() for s in args.scenarios.split(',') if s.strip()]
    pairs = [(g, s) for g in genes for s in scenarios]
    n_pairs_total = len(pairs)
    end_idx = min(args.end_idx, n_pairs_total)
    if args.start_idx > end_idx:
        print(f'start_idx {args.start_idx} > {end_idx}; nothing to do', flush=True)
        return
    pairs = pairs[args.start_idx - 1:end_idx]
    print(f'Simulation: {len(genes)} genes × {len(scenarios)} scenarios = '
          f'{n_pairs_total} (gene,scenario) pairs total; this task processes '
          f'pairs {args.start_idx}-{end_idx} ({len(pairs)} pairs)', flush=True)

    rows = []
    last_gid = None
    X = positions = gene_start = c = None
    for gid, sc in pairs:
        if gid != last_gid:
            X = None
            for cc in range(1, 23):
                d = os.path.join(args.data_dir, f'chr{cc}', gid)
                if os.path.isdir(d):
                    npz = np.load(os.path.join(d, 'gene_data.npz'), allow_pickle=True)
                    X = standardize(npz['X'])
                    positions = npz['positions']
                    gene_start = json.load(open(os.path.join(d, 'gene_info.json')))['gene_start']
                    c = cc
                    break
            last_gid = gid
        if X is None:
            print(f'  {gid}: gene_data.npz not found, skipping', flush=True)
            continue

        try:
            y, beta_true, gamma_true, z_true, blocks, a = simulate_gene(
                X, positions, gene_start, sc, args.seed)
        except Exception as e:
            print(f'  sim {gid} {sc}: FAILED {type(e).__name__}: {e}', flush=True)
            continue
        n, p = X.shape
        n_active_true = int(gamma_true.sum())

        for method, fit_fn in [
            ('lasso', lambda Xt,yt,Xv: fit_lasso(Xt,yt,Xv)),
            ('blup',  lambda Xt,yt,Xv: fit_blup(Xt,yt,Xv)),
            ('bslmm', lambda Xt,yt,Xv: fit_bslmm(Xt,yt,Xv)),
            ('bsBSLMM_block_only', lambda Xt,yt,Xv: fit_block_only(Xt,yt,Xv,blocks)),
            ('bsBSLMM',            lambda Xt,yt,Xv: fit_bsbslmm(Xt,yt,Xv,blocks,a)),
        ]:
            t0 = time.time()
            try:
                cv_avg = cv_r(X, y, fit_fn, seed=args.seed)
                _, beta_hat = fit_fn(X, y, X[:1])
                if np.std(beta_hat) > 1e-10 and np.std(beta_true) > 1e-10:
                    beta_corr = float(np.corrcoef(beta_hat, beta_true)[0,1])
                else:
                    beta_corr = float('nan')
                rows.append(dict(gene_id=gid, chrom=c, scenario=sc, method=method,
                                 n=n, p=p, n_active_true=n_active_true,
                                 cv_r=cv_avg, beta_corr=beta_corr,
                                 wall_s=time.time()-t0))
            except Exception as e:
                print(f'  fit {method} {gid} {sc}: FAILED {type(e).__name__}: {e}',
                      flush=True)
        print(f'  {gid:<22} sc={sc:<20} p={p:<5} n_active_true={n_active_true} done',
              flush=True)
        _checkpoint(rows, args.out_csv)         # incremental dump

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out_csv) or '.', exist_ok=True)
    df.to_csv(args.out_csv, index=False)
    print(f'\nWrote {args.out_csv}: {len(df)} rows', flush=True)


def _checkpoint(rows, out_csv):
    if not rows:
        return
    os.makedirs(os.path.dirname(out_csv) or '.', exist_ok=True)
    pd.DataFrame(rows).to_csv(out_csv, index=False)


if __name__ == '__main__':
    main()
