#!/usr/bin/env python3
"""
Stage 4-inference (benchmark protocol): Predict on held-out test set.

For each gene with a full-dev beta:
  1. Load beta.npz (includes positions, ref, alt from the dev stage)
  2. Query test VCF for the gene's cis-window via tabix
  3. Allele-aware match between dev and test SNPs
  4. Predict: y_hat = X_test @ beta_matched
  5. Compute test Pearson r, R², p-value
  6. Save test_results.json

Each worker independently opens the test VCF for its gene via tabix —
no full-chromosome load needed.

Usage (paths come from $DATA_DIR per README §1; resolved via
``bsbslmm.paths`` in production batch scripts):

    python scripts/inference_bsbslmm.py \
        --fulldev_dir results/benchmark_G/bsbslmm_fulldev_chr20 \
        --data_dir    data/real_G \
        --vcf_test    "$DATA_DIR/1KGP/split/1KGP_chr20_ALL_test.vcf.gz" \
        --expr_test   "$DATA_DIR/GEUVADIS/split/EUR/GEUVADIS_chr20_EUR_test_gene_exp_peer_adjusted.txt" \
        --output_dir  results/benchmark_G/bsbslmm_test_chr20
"""

# Pin BLAS BEFORE numpy.
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')
os.environ.setdefault('BLIS_NUM_THREADS', '1')

import argparse
import json
import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bsbslmm.data import (
    load_cis_genotypes_vcf, load_expression, align_samples, match_snps_by_allele,
)

META_COLS = {'CHROM', 'GeneStart', 'GeneEnd', 'TargetID', 'GeneName'}


def _infer_one_gene(
    gene_id, fulldev_dir, data_dir, output_dir,
    vcf_test_path, expr_row_dict, expr_samples_ordered,
    chrom,
):
    """Load dev-trained beta, predict on test set, compute metrics."""
    chr_prefix = f'chr{chrom}' if chrom else ''
    gene_out_dir = os.path.join(output_dir, chr_prefix, gene_id) if chr_prefix else os.path.join(output_dir, gene_id)
    result_file  = os.path.join(gene_out_dir, 'test_results.json')

    if os.path.exists(result_file):
        return f"{gene_id}: cached"

    fulldev_gene_dir = os.path.join(fulldev_dir, chr_prefix, gene_id) if chr_prefix else os.path.join(fulldev_dir, gene_id)
    beta_file = os.path.join(fulldev_gene_dir, 'beta.npz')
    if not os.path.exists(beta_file):
        return f"{gene_id}: no full-dev beta"

    from scipy.stats import pearsonr

    beta_data = np.load(beta_file, allow_pickle=True)
    beta = beta_data['beta']
    dev_positions = beta_data['positions']
    dev_ref = beta_data['ref'] if 'ref' in beta_data else None
    dev_alt = beta_data['alt'] if 'alt' in beta_data else None

    gene_info_file = os.path.join(data_dir, f'chr{chrom}', gene_id, 'gene_info.json')
    if not os.path.exists(gene_info_file):
        return f"{gene_id}: no gene_info"

    with open(gene_info_file) as f:
        gene_info = json.load(f)
    gene_start = int(gene_info['gene_start'])
    gene_end   = int(gene_info['gene_end'])
    gene_chrom = int(gene_info.get('chrom', chrom))

    # Test expression
    if gene_id not in expr_row_dict:
        return f"{gene_id}: gene not in test expression"
    expr_dict = expr_row_dict[gene_id]
    test_expr_with_data = [s for s in expr_samples_ordered if s in expr_dict]

    # Load test cis-genotypes via tabix
    test_dosage, test_pos, test_ref, test_alt, test_geno_samples = \
        load_cis_genotypes_vcf(
            vcf_test_path, gene_chrom, gene_start, gene_end,
            cis_window=1_000_000,
        )

    if test_dosage.shape[1] == 0:
        return f"{gene_id}: no test cis-SNPs"

    # Align test genotype samples with test expression samples
    geno_idx, _, common_test = align_samples(test_geno_samples, test_expr_with_data)
    if len(common_test) < 10:
        return f"{gene_id}: only {len(common_test)} test samples"

    y_test = np.array([expr_dict[s] for s in common_test], dtype=np.float32)
    X_test_raw = test_dosage[geno_idx, :]  # (n_test, p_test)

    # Standardize test X independently
    X_test = X_test_raw - X_test_raw.mean(axis=0)
    snp_std = X_test.std(axis=0)
    var_mask = snp_std > 1e-6
    X_test_std = np.zeros_like(X_test)
    X_test_std[:, var_mask] = X_test[:, var_mask] / (snp_std[var_mask] + 1e-8)

    # Standardize test y
    if y_test.std() < 1e-8:
        return f"{gene_id}: zero-variance test expression"
    y_test = (y_test - y_test.mean()) / (y_test.std() + 1e-8)

    # Allele-aware matching between dev and test SNPs
    if dev_ref is not None and dev_alt is not None:
        dev_idx, test_idx = match_snps_by_allele(
            dev_positions, dev_ref, dev_alt,
            test_pos, test_ref, test_alt,
        )
    else:
        # Fallback: position-only matching (legacy npz without ref/alt)
        dev_pos_set = {int(p): i for i, p in enumerate(dev_positions)}
        dev_idx, test_idx = [], []
        for j, tp in enumerate(test_pos.astype(int)):
            if tp in dev_pos_set:
                dev_idx.append(dev_pos_set[tp])
                test_idx.append(j)
        dev_idx = np.array(dev_idx, dtype=int)
        test_idx = np.array(test_idx, dtype=int)

    n_matched = len(dev_idx)
    if n_matched < 5:
        return f"{gene_id}: only {n_matched} SNPs matched between dev and test"

    # Build matched beta vector aligned to test SNP order
    matched_beta = np.zeros(test_dosage.shape[1])
    matched_beta[test_idx] = beta[dev_idx]

    os.makedirs(gene_out_dir, exist_ok=True)
    y_pred = X_test_std @ matched_beta

    n_test = len(y_test)
    if np.std(y_pred) > 1e-8 and np.std(y_test) > 1e-8:
        test_r, test_p = pearsonr(y_test, y_pred)
        test_r, test_p = float(test_r), float(test_p)
        test_r2 = test_r ** 2
    else:
        test_r, test_p, test_r2 = 0.0, 1.0, 0.0

    # Load CV R² for reference
    fulldev_result_file = os.path.join(fulldev_gene_dir, 'fulldev_result.json')
    avg_r2_cv = 0.0
    if os.path.exists(fulldev_result_file):
        with open(fulldev_result_file) as f:
            avg_r2_cv = json.load(f).get('avg_r2_cv', 0.0)

    result = {
        'gene_id': gene_id,
        'gene_name': gene_info.get('gene_name'),
        'chrom': gene_chrom,
        'gene_start': gene_start,
        'gene_end': gene_end,
        'avg_r2_cv': avg_r2_cv,
        'test_pearson_r': test_r,
        'test_r2': test_r2,
        'test_p_value': test_p,
        'n_test': n_test,
        'n_snps_matched': n_matched,
        'n_snps_dev': len(beta),
        'status': 'success',
    }

    with open(result_file, 'w') as f:
        json.dump(result, f, indent=2)

    return f"{gene_id}: test_r={test_r:.3f} (n_test={n_test}, matched={n_matched}/{len(beta)})"


def _resolve_n_jobs(cli_value):
    if cli_value > 0:
        return cli_value
    env = os.environ.get('SLURM_CPUS_PER_TASK')
    if env:
        return max(1, int(env))
    return max(1, os.cpu_count() or 1)


def main():
    parser = argparse.ArgumentParser(description="Inference on test set using full-dev bsBSLMM beta")
    parser.add_argument('--fulldev_dir', type=str, default='results/benchmark_G/bsbslmm_fulldev')
    parser.add_argument('--data_dir',    type=str, default='data/real_G')
    parser.add_argument('--vcf_test',    type=str, required=True,
                        help='Test VCF (tabix-indexed)')
    parser.add_argument('--expr_test',   type=str, required=True,
                        help='Test expression file (TIGAR format)')
    parser.add_argument('--output_dir',  type=str, default='results/benchmark_G/bsbslmm_test')
    parser.add_argument('--chr', type=int, default=20)
    parser.add_argument('--gene_index',  type=int, default=None)
    parser.add_argument('--start_index', type=int, default=None)
    parser.add_argument('--end_index',   type=int, default=None)
    parser.add_argument('--n_jobs',      type=int, default=0)
    args = parser.parse_args()

    args.n_jobs = _resolve_n_jobs(args.n_jobs)

    # Load test expression (small, kept in parent)
    print("Loading test expression ...", flush=True)
    test_expr_df, test_expr_samples = load_expression(args.expr_test)
    print(f"  Test expression: {len(test_expr_df)} genes × "
          f"{len(test_expr_samples)} samples", flush=True)

    # Pre-build per-gene expression dicts so workers are self-contained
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

    # Gene list (per-chromosome layout)
    gene_list_file = os.path.join(args.data_dir, f'gene_list_chr{args.chr}.txt')
    with open(gene_list_file) as f:
        all_genes = [l.strip() for l in f if l.strip()]

    if args.gene_index is not None:
        gene_subset = [all_genes[args.gene_index - 1]]
    elif args.start_index is not None:
        s = args.start_index - 1
        e = args.end_index if args.end_index else len(all_genes)
        gene_subset = all_genes[s:e]
    else:
        gene_subset = all_genes

    # Filter to genes that have full-dev beta
    chr_prefix = f'chr{args.chr}'
    gene_subset = [g for g in gene_subset
                   if os.path.exists(os.path.join(
                       args.fulldev_dir, chr_prefix, g, 'beta.npz'))]
    print(f"Inference: {len(gene_subset)} gene(s) with full-dev beta, "
          f"n_jobs={args.n_jobs}", flush=True)

    # loky backend: each worker opens the VCF independently via tabix
    statuses = Parallel(n_jobs=args.n_jobs, backend='loky', verbose=10)(
        delayed(_infer_one_gene)(
            gid, args.fulldev_dir, args.data_dir, args.output_dir,
            args.vcf_test, expr_row_dict, test_expr_samples,
            args.chr,
        )
        for gid in gene_subset
    )

    n_ok  = sum(1 for s in statuses if 'test_r=' in s or 'cached' in s)
    n_err = sum(1 for s in statuses if 'no ' in s or 'only' in s or 'zero' in s)
    print(f"\nDone: {n_ok}/{len(statuses)} tested, {n_err} skipped/errors",
          flush=True)


if __name__ == '__main__':
    main()
