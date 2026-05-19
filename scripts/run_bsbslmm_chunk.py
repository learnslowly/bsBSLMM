#!/usr/bin/env python3
"""Run bsBSLMM (canonical: (TSS-distance-aware π_s) CV + fulldev on a chunk
of genes (used by Slurm array)."""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.model_selection import KFold
from joblib import Parallel, delayed

from bsbslmm.bsbslmm_mcmc import bsbslmm_gibbs, predict_bsbslmm
from bsbslmm.blocks import compute_ld_matrix, partition_blocks


def find_gene_dir(data_dir, gid):
    for c in range(1, 23):
        d = os.path.join(data_dir, f'chr{c}', gid)
        if os.path.isdir(d):
            return d, c
    return None, None


def standardize(M):
    M = M - M.mean(axis=0)
    sd = M.std(axis=0); sd[sd < 1e-10] = 1.0
    return M / sd


def _build_blocks(X, positions, r2_thresh=0.1, max_block_size=200, min_block_size=5):
    R2 = compute_ld_matrix(X)
    return partition_blocks(positions, R2, r2_thresh, max_block_size, min_block_size)


def _tss_dist_feature(positions, tss, scale=1e6):
    """Per-SNP normalised |position − TSS|. Scale by 1Mbp so cis-window
    SNPs land in [0, 1]. ``tss`` must be the true transcription start
    coordinate, which is strand-dependent: ``gene_start`` for + strand
    genes and ``gene_end`` for − strand genes. See ``_resolve_tss``."""
    return np.abs(positions.astype(np.float64) - float(tss)) / float(scale)


def _resolve_tss(info):
    """Return the true TSS from a ``gene_info.json`` dict.

    Order of preference:
      1. ``info['tss']`` if explicitly stored;
      2. else strand-aware (``gene_start`` for +, ``gene_end`` for −);
      3. else legacy fallback to ``gene_start`` (leftmost coordinate,
         which equals TSS only for + strand genes).
    """
    if 'tss' in info:
        return int(info['tss']), 'explicit'
    strand = info.get('strand')
    if strand == '+':
        return int(info['gene_start']), 'strand-aware'
    if strand == '-':
        return int(info['gene_end']), 'strand-aware'
    # Legacy: no strand information in gene_info.json — reproduce the
    # original (gene_start-only) behaviour and let the caller log a warning.
    return int(info['gene_start']), 'legacy_gene_start'


def _run_one_fold(gid, fold, tr_idx, va_idx, X, y, positions, tss,
                  n_iter, n_burn, n_thin, seed):
    Xt, yt = X[tr_idx], y[tr_idx]
    Xv, yv = X[va_idx], y[va_idx]
    blocks = _build_blocks(Xt, positions)
    a_per_snp = _tss_dist_feature(positions, tss)
    try:
        result = bsbslmm_gibbs(
            Xt, yt, blocks, a_per_snp,
            n_iter=n_iter, n_burn=n_burn, n_thin=n_thin,
            seed=seed + fold, verbose=False,
        )
        y_pred = predict_bsbslmm(Xv, Xt, yt, result)
        r = float(pearsonr(yv, y_pred)[0]) if np.std(y_pred) > 1e-10 else 0.0
        return {
            'gene_id': gid, 'fold': fold, 'r': r, 'status': 'success',
            'alpha_mean': result['alpha_mean'],
            'beta_coef_mean': result['beta_coef_mean'],
        }
    except Exception as e:
        return {'gene_id': gid, 'fold': fold, 'r': 0.0,
                'status': f'failed: {type(e).__name__}: {e}'}


def _run_one_gene_fulldev(gid, X, y, positions, tss, ref, alt, chrom,
                          fdev_dir, n_iter, n_burn, n_thin, seed):
    blocks = _build_blocks(X, positions)
    a_per_snp = _tss_dist_feature(positions, tss)
    try:
        result = bsbslmm_gibbs(
            X, y, blocks, a_per_snp,
            n_iter=n_iter, n_burn=n_burn, n_thin=n_thin,
            seed=seed, verbose=False,
        )
        beta = result['beta_mean']
        out_dir = os.path.join(fdev_dir, f'chr{chrom}', gid)
        os.makedirs(out_dir, exist_ok=True)
        save_dict = dict(
            beta=beta.astype(np.float32),
            beta_std=result.get('beta_std', np.zeros_like(beta)).astype(np.float32),
            beta_q025=result.get('beta_q025', beta).astype(np.float32),
            beta_q975=result.get('beta_q975', beta).astype(np.float32),
            positions=positions,
        )
        if ref is not None: save_dict['ref'] = ref
        if alt is not None: save_dict['alt'] = alt
        np.savez_compressed(os.path.join(out_dir, 'beta.npz'), **save_dict)
        meta = {
            'gene_id': gid, 'chrom': chrom,
            'n': int(X.shape[0]), 'p': int(X.shape[1]),
            'n_blocks': len(blocks),
            'n_active_blocks_mean': float(np.sum(result['zeta_mean'] >= 0.5)),
            'n_active_snps_mean': float(np.sum(result['gamma_mean'] >= 0.5)),
            'alpha_mean': result['alpha_mean'],
            'beta_coef_mean': result['beta_coef_mean'],
            'pi_block_mean': result['pi_block_mean'],
            'sigma2_mean': result['sigma2_mean'],
            'sigma_a2_mean': result['sigma_a2_mean'],
            'sigma_b2_mean': result['sigma_b2_mean'],
            'mh_accept_rate': float(result['mh_accepts']) /
                              max(result['mh_total_proposals'], 1),
            'status': 'success',
        }
        with open(os.path.join(out_dir, 'fulldev_result.json'), 'w') as f:
            json.dump(meta, f, indent=2)
        return meta
    except Exception as e:
        return {'gene_id': gid, 'status': f'failed: {type(e).__name__}: {e}'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gene_list', required=True)
    ap.add_argument('--start_idx', type=int, required=True, help='1-indexed inclusive')
    ap.add_argument('--end_idx', type=int, required=True, help='1-indexed inclusive')
    ap.add_argument('--data_dir', default='data/real_G')
    ap.add_argument('--cv_out_csv', required=True,
                    help='per-task CV summary CSV')
    ap.add_argument('--fdev_dir', required=True)
    ap.add_argument('--n_iter', type=int, default=5000)
    ap.add_argument('--n_burn', type=int, default=2500)
    ap.add_argument('--n_thin', type=int, default=25)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--n_jobs', type=int, default=-1)
    args = ap.parse_args()

    with open(args.gene_list) as f:
        all_genes = [l.strip() for l in f if l.strip()]
    genes = all_genes[args.start_idx - 1:args.end_idx]
    print(f'Chunk {args.start_idx}-{args.end_idx}: {len(genes)} genes (bsBSLMM (TSS-aware))',
          flush=True)
    print(f'  n_iter={args.n_iter}, n_burn={args.n_burn}, n_thin={args.n_thin}',
          flush=True)
    print(f'  n_jobs={args.n_jobs}', flush=True)

    gene_data = {}
    n_legacy_tss = [0]
    for gid in genes:
        d, chrom = find_gene_dir(args.data_dir, gid)
        if d is None:
            print(f'  skip {gid}: not found', flush=True)
            continue
        npz = np.load(os.path.join(d, 'gene_data.npz'), allow_pickle=True)
        X = standardize(npz['X'])
        y = npz['y']
        y = (y - y.mean()) / max(y.std(), 1e-10)
        positions = npz['positions']
        ref = npz['ref'] if 'ref' in npz else None
        alt = npz['alt'] if 'alt' in npz else None

        # TSS comes from gene_info.json (strand-aware; falls back to
        # gene_start with a warning for legacy infos that lack 'strand').
        info_path = os.path.join(d, 'gene_info.json')
        if not os.path.exists(info_path):
            print(f'  skip {gid}: no gene_info.json', flush=True)
            continue
        with open(info_path) as f:
            info = json.load(f)
        if info.get('gene_start') is None:
            print(f'  skip {gid}: no gene_start in info', flush=True)
            continue
        tss, tss_src = _resolve_tss(info)
        if tss_src == 'legacy_gene_start':
            n_legacy_tss[0] += 1

        gene_data[gid] = (X, y, positions, tss, ref, alt, chrom)
    if n_legacy_tss[0]:
        print(f'  NOTE: {n_legacy_tss[0]}/{len(gene_data)} genes used the '
              f'legacy gene_start TSS (no strand info in gene_info.json); '
              f're-run prepare_real_G.py with --gtf to enable strand-aware '
              f'TSS for + and − strand genes.', flush=True)
    print(f'Loaded {len(gene_data)}/{len(genes)} genes', flush=True)

    # CV
    print(f'\nCV across {len(gene_data) * 5} fold-tasks...', flush=True)
    cv_tasks = []
    for gid, (X, y, positions, gene_start, _, _, _) in gene_data.items():
        kf = KFold(n_splits=5, shuffle=True, random_state=args.seed)
        for fold, (tr, va) in enumerate(kf.split(X)):
            cv_tasks.append((gid, fold, tr, va))

    t0 = time.time()
    cv_rows = Parallel(n_jobs=args.n_jobs, backend='loky', verbose=10)(
        delayed(_run_one_fold)(
            gid, fold, tr, va,
            gene_data[gid][0], gene_data[gid][1], gene_data[gid][2],
            gene_data[gid][3],
            args.n_iter, args.n_burn, args.n_thin, args.seed,
        ) for gid, fold, tr, va in cv_tasks
    )
    print(f'CV: {time.time()-t0:.1f}s', flush=True)

    cv_df = pd.DataFrame(cv_rows)
    cv_summary = cv_df.groupby('gene_id').agg(
        cv_avg_r=('r', 'mean'),
        cv_mean_r2=('r', lambda s: float(np.mean([r**2 for r in s if r > 0]) if any(r > 0 for r in s) else 0.0)),
        alpha_mean=('alpha_mean', 'mean'),
        beta_coef_mean=('beta_coef_mean', 'mean'),
    ).reset_index()
    os.makedirs(os.path.dirname(args.cv_out_csv) or '.', exist_ok=True)
    cv_summary.to_csv(args.cv_out_csv, index=False)
    print(f'Wrote {args.cv_out_csv}', flush=True)

    # Fulldev
    print(f'\nFulldev across {len(gene_data)} genes...', flush=True)
    t0 = time.time()
    fdev_rows = Parallel(n_jobs=args.n_jobs, backend='loky', verbose=10)(
        delayed(_run_one_gene_fulldev)(
            gid, gene_data[gid][0], gene_data[gid][1], gene_data[gid][2],
            gene_data[gid][3], gene_data[gid][4], gene_data[gid][5],
            gene_data[gid][6],
            args.fdev_dir, args.n_iter, args.n_burn, args.n_thin, args.seed,
        ) for gid in gene_data
    )
    print(f'Fulldev: {time.time()-t0:.1f}s', flush=True)

    n_success = sum(1 for r in fdev_rows if r.get('status') == 'success')
    print(f'Successful fulldev: {n_success}/{len(fdev_rows)}', flush=True)


if __name__ == '__main__':
    main()
