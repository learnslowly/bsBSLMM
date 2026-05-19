#!/usr/bin/env python3
"""
BSLMM (GEMMA) benchmark on real GEUVADIS chr20.

Runs all three benchmark stages in a single per-gene worker, mirroring the
pipeline used for bsBSLMM (5-fold CV → full-dev retrain → test inference):

    Stage 2-CV      KFold(5, shuffle=True, random_state=42), per-fold
                    BSLMM fit, per-fold Pearson r² averaged to avg_r2_cv.
                    Written to results/benchmark_G/bslmm_cv/{gene}/cv_results.json
    Stage 3-fulldev If avg_r2_cv >= cv_r2_threshold, refit BSLMM on the full
                    dev set and save beta.npz (positions + per-SNP weights).
                    Written to results/benchmark_G/bslmm_fulldev/{gene}/beta.npz
    Stage 4-test    Extract cis-SNPs from the held-out test genotype,
                    standardize independently, position-match against dev
                    beta, predict y_hat = X_test @ beta_matched, compute
                    test Pearson r / R² / p-value.
                    Written to results/benchmark_G/bslmm_test/{gene}/test_results.json

Every file format matches the bsBSLMM / SA-EN conventions so the existing
analysis code can load BSLMM alongside the other methods.

Usage:
    python scripts/fit_bslmm_benchmark_G.py \
        --data_dir   data/real_G \
        --vcf_test   /path/to/1KGP_chr20_ALL_test.vcf.gz \
        --expr_test  /path/to/GEUVADIS_chr20_EUR_test_gene_exp_peer_adjusted.txt \
        --output_dir results/benchmark_G
"""

# Pin BLAS threads BEFORE numpy so joblib workers don't oversubscribe cores.
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')
os.environ.setdefault('BLIS_NUM_THREADS', '1')

import argparse
import json
import sys
import tempfile
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bsbslmm.data import (
    load_cis_genotypes_vcf, load_expression, align_samples, match_snps_by_allele,
)

META_COLS = {'CHROM', 'GeneStart', 'GeneEnd', 'TargetID', 'GeneName'}


def _fit_bslmm_once(X, y, seed, n_burn, n_sample, gemma_binary, timeout):
    """Thin wrapper so the ctor import is lazy inside the worker."""
    from bsbslmm.bslmm import fit_bslmm
    with tempfile.TemporaryDirectory(prefix='bslmm_') as wd:
        return fit_bslmm(
            X, y,
            n_burn=n_burn, n_sample=n_sample,
            gemma_binary=gemma_binary, seed=seed,
            work_dir=wd, keep_work_dir=False, timeout=timeout,
        )


def _bslmm_one_gene(
    gene_id, data_dir,
    cv_out_dir, fulldev_out_dir, test_out_dir,
    cv_seed, cv_r2_threshold,
    n_burn, n_sample, gemma_binary, timeout,
    vcf_test_path, expr_row_dict, test_expr_samples,
    chrom,
):
    """Run 5-fold CV → fulldev → test inference for one gene."""
    chr_dir = f'chr{chrom}'
    cv_file   = os.path.join(cv_out_dir,   chr_dir, gene_id, 'cv_results.json')
    test_file = os.path.join(test_out_dir, chr_dir, gene_id, 'test_results.json')

    if os.path.exists(cv_file) and os.path.exists(test_file):
        return f"{gene_id}: cached"

    gene_data_dir = os.path.join(data_dir, chr_dir, gene_id)
    if not os.path.exists(os.path.join(gene_data_dir, '.done')):
        return f"{gene_id}: no prepared data"

    import warnings
    from scipy.stats import pearsonr
    from sklearn.model_selection import KFold

    data = np.load(os.path.join(gene_data_dir, 'gene_data.npz'))
    X = data['X']
    y = data['y']
    positions = data['positions']
    n, p = X.shape

    with open(os.path.join(gene_data_dir, 'gene_info.json')) as f:
        gene_info = json.load(f)
    gene_start = int(gene_info['gene_start'])
    gene_end   = int(gene_info['gene_end'])

    # ---- Stage 2-CV: 5-fold Pearson r² (TIGAR-aligned) ----
    kfold = KFold(n_splits=5, shuffle=True, random_state=cv_seed)
    fold_results = []

    for fold_idx, (train_idx, val_idx) in enumerate(kfold.split(X)):
        X_train, y_train = X[train_idx], y[train_idx]
        X_val,   y_val   = X[val_idx],   y[val_idx]

        try:
            fit = _fit_bslmm_once(
                X_train, y_train,
                seed=cv_seed + fold_idx,
                n_burn=n_burn, n_sample=n_sample,
                gemma_binary=gemma_binary, timeout=timeout,
            )
            y_pred = X_val @ fit.beta
            if np.std(y_pred) > 1e-8 and np.std(y_val) > 1e-8:
                with warnings.catch_warnings():
                    warnings.filterwarnings('ignore', message='An input array is.*constant')
                    fold_r, fold_p = pearsonr(y_val, y_pred)
                # OLS R² = Pearson r² — matches TIGAR's sm.OLS(...).rsquared
                # and is what bsbslmm/en_cv_G use so all four methods are
                # compared on identical definitions.
                fold_r2 = float(fold_r) ** 2
            else:
                fold_r, fold_r2, fold_p = 0.0, 0.0, 1.0

            fold_results.append({
                'fold': fold_idx,
                'pearson_r': float(fold_r),
                'r2': float(fold_r2),
                'p_value': float(fold_p),
                'n_train': int(len(train_idx)),
                'n_val':   int(len(val_idx)),
                'n_active_gamma_gt_0p5': int((fit.gamma > 0.5).sum()),
                'pve': fit.pve, 'pge': fit.pge,
                'runtime_sec': fit.runtime_sec,
                'status': 'success',
            })
        except Exception as e:
            fold_results.append({
                'fold': fold_idx, 'pearson_r': 0.0, 'r2': 0.0,
                'status': 'error', 'error': str(e),
            })

    successful_folds = [f for f in fold_results if f['status'] == 'success']
    n_success = len(successful_folds)

    if n_success > 0:
        fold_r2_values = [f['r2']        for f in successful_folds]
        fold_r_values  = [f['pearson_r'] for f in successful_folds]
        avg_r2_cv = float(np.mean(fold_r2_values))
        cv_result = {
            'gene_id': gene_id,
            'gene_name': gene_info.get('gene_name'),
            'n': int(n), 'p': int(p),
            'n_folds': 5, 'n_folds_success': n_success,
            'avg_r2_cv': avg_r2_cv,
            'std_r2_cv': float(np.std(fold_r2_values)),
            'avg_r_cv':  float(np.mean(fold_r_values)),
            'std_r_cv':  float(np.std(fold_r_values)),
            'cv_r2_ebmgp_style': float(np.mean(fold_r_values)) ** 2,
            'folds_positive_r': int(sum(1 for r in fold_r_values if r > 0)),
            'n_burn':   n_burn,
            'n_sample': n_sample,
            'fold_results': fold_results,
            'status': 'success',
        }
    else:
        avg_r2_cv = 0.0
        cv_result = {
            'gene_id': gene_id, 'n': int(n), 'p': int(p),
            'avg_r2_cv': 0.0, 'avg_r_cv': 0.0,
            'fold_results': fold_results, 'status': 'error',
        }

    os.makedirs(os.path.join(cv_out_dir, chr_dir, gene_id), exist_ok=True)
    with open(cv_file, 'w') as f:
        json.dump(cv_result, f, indent=2)

    # ---- Stage 3-fulldev: retrain on all dev samples (if passes gate) ----
    if avg_r2_cv < cv_r2_threshold:
        return f"{gene_id}: cv_r2={avg_r2_cv:.4f} < {cv_r2_threshold}"

    try:
        fit_full = _fit_bslmm_once(
            X, y,
            seed=cv_seed,
            n_burn=n_burn, n_sample=n_sample,
            gemma_binary=gemma_binary, timeout=timeout,
        )
        beta = fit_full.beta.astype(np.float32)
    except Exception as e:
        return f"{gene_id}: fulldev error ({e})"

    # Load ref/alt from prepared data
    gene_data_npz = np.load(os.path.join(gene_data_dir, 'gene_data.npz'),
                            allow_pickle=True)
    dev_ref = gene_data_npz['ref'] if 'ref' in gene_data_npz else None
    dev_alt = gene_data_npz['alt'] if 'alt' in gene_data_npz else None

    os.makedirs(os.path.join(fulldev_out_dir, chr_dir, gene_id), exist_ok=True)
    save_dict = dict(
        beta=beta,
        positions=positions,
        alpha=fit_full.alpha.astype(np.float32),
        sparse_beta=fit_full.sparse_beta.astype(np.float32),
        gamma=fit_full.gamma.astype(np.float32),
    )
    if dev_ref is not None:
        save_dict['ref'] = dev_ref
    if dev_alt is not None:
        save_dict['alt'] = dev_alt
    np.savez_compressed(
        os.path.join(fulldev_out_dir, chr_dir, gene_id, 'beta.npz'),
        **save_dict,
    )
    with open(os.path.join(fulldev_out_dir, chr_dir, gene_id, 'fulldev_result.json'), 'w') as f:
        json.dump({
            'gene_id': gene_id,
            'avg_r2_cv': avg_r2_cv,
            'pve': fit_full.pve, 'pge': fit_full.pge,
            'n_active_gamma_gt_0p5': int((fit_full.gamma > 0.5).sum()),
            'runtime_sec': fit_full.runtime_sec,
            'n_burn': n_burn, 'n_sample': n_sample,
        }, f, indent=2)

    # ---- Stage 4-test: predict on held-out test set ----
    if vcf_test_path is None:
        return f"{gene_id}: cv_r2={avg_r2_cv:.4f} (no test data)"

    if gene_id not in expr_row_dict:
        return f"{gene_id}: not in test expression"
    expr_dict = expr_row_dict[gene_id]
    test_expr_with_data = [s for s in test_expr_samples if s in expr_dict]

    gene_chrom = int(gene_info.get('chrom', chrom))
    test_dosage_cis, test_pos, test_ref, test_alt, test_geno_samples = \
        load_cis_genotypes_vcf(
            vcf_test_path, gene_chrom, gene_start, gene_end,
            cis_window=1_000_000,
        )

    if test_dosage_cis.shape[1] == 0:
        return f"{gene_id}: no test cis-SNPs"

    geno_idx, _, common_test = align_samples(test_geno_samples, test_expr_with_data)
    if len(common_test) < 10:
        return f"{gene_id}: only {len(common_test)} test samples"

    y_test = np.array([expr_dict[s] for s in common_test], dtype=np.float32)
    X_test_raw = test_dosage_cis[geno_idx, :]  # (n_test, p_test)
    X_test = X_test_raw - X_test_raw.mean(axis=0)
    snp_std = X_test.std(axis=0)
    var_mask = snp_std > 1e-6
    X_test_std = np.zeros_like(X_test)
    X_test_std[:, var_mask] = X_test[:, var_mask] / (snp_std[var_mask] + 1e-8)

    if y_test.std() < 1e-8:
        return f"{gene_id}: zero-variance test expression"
    y_test = (y_test - y_test.mean()) / (y_test.std() + 1e-8)

    # Allele-aware matching
    if dev_ref is not None and dev_alt is not None:
        d_idx, t_idx = match_snps_by_allele(
            positions, dev_ref, dev_alt, test_pos, test_ref, test_alt,
        )
    else:
        dev_pos_set = {int(pp): i for i, pp in enumerate(positions)}
        d_idx, t_idx = [], []
        for j, tp in enumerate(test_pos.astype(int)):
            if tp in dev_pos_set:
                d_idx.append(dev_pos_set[tp])
                t_idx.append(j)
        d_idx = np.array(d_idx, dtype=int)
        t_idx = np.array(t_idx, dtype=int)

    n_matched = len(d_idx)
    if n_matched < 5:
        return f"{gene_id}: only {n_matched} matched SNPs"

    matched_beta = np.zeros(test_dosage_cis.shape[1])
    matched_beta[t_idx] = beta[d_idx]

    y_pred_test = X_test_std @ matched_beta
    n_test = len(y_test)
    if np.std(y_pred_test) > 1e-8:
        with warnings.catch_warnings():
            warnings.filterwarnings('ignore', message='An input array is.*constant')
            test_r, test_p = pearsonr(y_test, y_pred_test)
        test_r2 = float(test_r) ** 2  # Pearson r² — matches TIGAR
    else:
        test_r, test_p, test_r2 = 0.0, 1.0, 0.0

    test_result = {
        'gene_id': gene_id,
        'gene_name': gene_info.get('gene_name'),
        'avg_r2_cv': avg_r2_cv,
        'test_pearson_r': float(test_r),
        'test_r2': float(test_r2),
        'test_p_value': float(test_p),
        'n_test': n_test,
        'n_snps_matched': n_matched,
        'n_snps_dev': len(beta),
        'status': 'success',
    }
    os.makedirs(os.path.join(test_out_dir, chr_dir, gene_id), exist_ok=True)
    with open(test_file, 'w') as f:
        json.dump(test_result, f, indent=2)

    return (f"{gene_id}: cv_r2={avg_r2_cv:.3f} test_r={test_r:+.3f} "
            f"(matched={n_matched}/{len(beta)})")


def _resolve_n_jobs(cli_value):
    if cli_value > 0:
        return cli_value
    env = os.environ.get('SLURM_CPUS_PER_TASK')
    if env:
        return max(1, int(env))
    return max(1, os.cpu_count() or 1)


def main():
    parser = argparse.ArgumentParser(
        description="BSLMM benchmark (CV + fulldev + test, same pipeline as bsBSLMM)")
    parser.add_argument('--data_dir',   type=str, default='data/real_G')
    parser.add_argument('--vcf_test',   type=str, required=True,
                        help='Test VCF (tabix-indexed)')
    parser.add_argument('--expr_test',  type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='results/benchmark_G',
                        help='Base output dir; creates bslmm_cv/, bslmm_fulldev/, bslmm_test/ underneath')
    parser.add_argument('--cv_seed', type=int, default=42)
    parser.add_argument('--cv_r2_threshold', type=float, default=0.01,
                        help='Fittable gate matching TIGAR paper (Nagpal 2019, AJHG): CV R² > 0.01')
    parser.add_argument('--gene_index',  type=int, default=None)
    parser.add_argument('--start_index', type=int, default=None)
    parser.add_argument('--end_index',   type=int, default=None)
    parser.add_argument('--gene_list', type=str, default=None,
                        help='Path to gene list file (default: <data_dir>/gene_list.txt)')
    parser.add_argument('--chr', type=int, default=20)
    parser.add_argument('--n_jobs', type=int, default=0)
    parser.add_argument('--n_burn',   type=int, default=10_000)
    parser.add_argument('--n_sample', type=int, default=100_000)
    parser.add_argument('--gemma_binary', type=str,
                        default=os.environ.get('GEMMA_BIN', 'gemma'))
    parser.add_argument('--timeout', type=float, default=3600.0)
    args = parser.parse_args()

    args.n_jobs = _resolve_n_jobs(args.n_jobs)
    cv_out_dir      = os.path.join(args.output_dir, 'bslmm_cv')
    fulldev_out_dir = os.path.join(args.output_dir, 'bslmm_fulldev')
    test_out_dir    = os.path.join(args.output_dir, 'bslmm_test')
    for d in [cv_out_dir, fulldev_out_dir, test_out_dir]:
        os.makedirs(d, exist_ok=True)

    # Load test expression (small, kept in parent).
    # Test genotypes are queried per-gene via tabix inside each worker.
    print("Loading test expression ...", flush=True)
    test_expr_df, test_expr_samples = load_expression(args.expr_test)
    print(f"  Test expression: {len(test_expr_df)} genes × {len(test_expr_samples)} samples",
          flush=True)

    # Pre-build per-gene expression dicts
    expr_row_dict = {}
    for _, row in test_expr_df.iterrows():
        gid = row['TargetID']
        d = {}
        for k in row.index:
            if k in META_COLS:
                continue
            v = row[k]
            if pd.isna(v):
                continue
            d[k] = float(v)
        expr_row_dict[gid] = d

    gene_list_file = args.gene_list or os.path.join(args.data_dir, 'gene_list.txt')
    with open(gene_list_file) as f:
        all_genes = [l.strip() for l in f if l.strip()]

    if args.gene_index is not None:
        gi = args.gene_index - 1
        gene_subset = [all_genes[gi]]
    elif args.start_index is not None:
        s = args.start_index - 1
        e = args.end_index if args.end_index else len(all_genes)
        gene_subset = all_genes[s:e]
    else:
        gene_subset = all_genes

    print(f"BSLMM benchmark: {len(gene_subset)} gene(s), n_jobs={args.n_jobs}, "
          f"burn={args.n_burn}, sample={args.n_sample}", flush=True)

    # loky backend: each worker opens the VCF independently via tabix.
    # BSLMM fits are dominated by GEMMA subprocess time so process-level
    # isolation is fine and avoids GIL contention in cyvcf2.
    statuses = Parallel(n_jobs=args.n_jobs, backend='loky', verbose=10)(
        delayed(_bslmm_one_gene)(
            gid, args.data_dir,
            cv_out_dir, fulldev_out_dir, test_out_dir,
            args.cv_seed, args.cv_r2_threshold,
            args.n_burn, args.n_sample, args.gemma_binary, args.timeout,
            args.vcf_test, expr_row_dict, test_expr_samples,
            args.chr,
        )
        for gid in gene_subset
    )

    n_ok   = sum(1 for s in statuses if 'test_r=' in s or 'cached' in s)
    n_cv   = sum(1 for s in statuses if 'cv_r2=' in s and 'test_r=' not in s)
    n_skip = sum(1 for s in statuses if 'no prepared' in s)
    print(f"\nDone: {n_ok} with test results, {n_cv} CV-only, {n_skip} skipped",
          flush=True)


if __name__ == '__main__':
    main()
