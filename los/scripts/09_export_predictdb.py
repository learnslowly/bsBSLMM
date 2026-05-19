#!/usr/bin/env python3
"""LOS step 09 — export PredictDB SQLite + covariance for S-PrediXcan.

For each (pop ∈ {CA,AA}, method ∈ {bsbslmm,bslmm}):

  Per-gene workflow:
    - load fulldev beta.npz to get posterior-mean β (length = p_window)
    - load test_results.json for CV/test r²
    - if BSLMM, ref/alt come from data/los_{pop}/chr{N}/{GENE}/gene_data.npz
    - keep top-K SNPs (default 100) by |β|
    - varID = chr{N}_{pos}_{ref}_{alt}_b38, rsid = varID
    - weight = β_j  (after top-K filter)
    - covariance = LD among those K SNPs computed from gene_data.npz X

  Output:
    predictdb/los_{pop}_{method}.db          — SQLite (weights + extra)
    predictdb/los_{pop}_{method}.txt.gz      — covariance (GENE RSID1 RSID2 VALUE)

CV/test gate: only genes with cv_r² ≥ 0.01 AND test_r success are exported.
"""
import argparse
import gzip
import json
import os
import sqlite3
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = os.environ.get(
    'PROJECT_ROOT', '/path/to/bsBSLMM')


def load_test_json(p):
    if not os.path.exists(p):
        return None
    try:
        d = json.load(open(p))
        if d.get('status') != 'success':
            return None
        return d
    except Exception:
        return None


def load_gene_data(pop, chrom, gene):
    p = f'{PROJECT_ROOT}/data/los_{pop}/chr{chrom}/{gene}/gene_data.npz'
    if not os.path.exists(p):
        return None
    return np.load(p, allow_pickle=True)


def load_fulldev_beta(method, pop, chrom, gene):
    if method == 'bsbslmm':
        p = f'{PROJECT_ROOT}/results/los_{pop}/bsbslmm_fulldev_chr{chrom}/chr{chrom}/{gene}/beta.npz'
    else:
        p = f'{PROJECT_ROOT}/results/los_{pop}/bslmm_fulldev/chr{chrom}/{gene}/beta.npz'
    if not os.path.exists(p):
        return None
    try:
        return np.load(p, allow_pickle=True)
    except Exception as e:
        print(f'  load_fulldev_beta error {gene}: {e}', flush=True)
        return None


def load_test_results(method, pop, chrom, gene):
    if method == 'bsbslmm':
        p = f'{PROJECT_ROOT}/results/los_{pop}/bsbslmm_test_chr{chrom}/chr{chrom}/{gene}/test_results.json'
    else:
        p = f'{PROJECT_ROOT}/results/los_{pop}/bslmm_test/chr{chrom}/{gene}/test_results.json'
    return load_test_json(p)


def discover_genes(method, pop, chrom):
    """List genes that have both a fulldev beta.npz and a test_results.json."""
    if method == 'bsbslmm':
        fd_root = f'{PROJECT_ROOT}/results/los_{pop}/bsbslmm_fulldev_chr{chrom}/chr{chrom}'
        ts_root = f'{PROJECT_ROOT}/results/los_{pop}/bsbslmm_test_chr{chrom}/chr{chrom}'
    else:
        fd_root = f'{PROJECT_ROOT}/results/los_{pop}/bslmm_fulldev/chr{chrom}'
        ts_root = f'{PROJECT_ROOT}/results/los_{pop}/bslmm_test/chr{chrom}'
    if not os.path.exists(fd_root):
        return []
    fd_genes = set(os.listdir(fd_root))
    ts_genes = set(os.listdir(ts_root)) if os.path.exists(ts_root) else set()
    return sorted(fd_genes & ts_genes)


def build_one(method, pop, chrom, gene, top_k):
    """Returns (weight_rows, cov_rows, extra_row) or None.

    Always pull ref/alt/positions from gene_data.npz (freshly produced, no
    pickle issues). beta.npz is only used for the float beta array — its
    object-typed ref/alt columns are bypassed.
    """
    npz = load_fulldev_beta(method, pop, chrom, gene)
    if npz is None:
        return None
    if 'beta' not in npz.files:
        return None
    beta = np.asarray(npz['beta'], dtype=np.float64)
    if not np.isfinite(beta).all():
        beta = np.nan_to_num(beta)
    if (beta == 0).all():
        return None

    gd = load_gene_data(pop, chrom, gene)
    if gd is None or 'positions' not in gd.files:
        return None
    positions = np.asarray(gd['positions'], dtype=np.int64)
    ref = np.asarray(gd['ref'], dtype=object)
    alt = np.asarray(gd['alt'], dtype=object)

    p = len(beta)
    if p != len(positions):
        return None

    # top-K by |β|
    idx = np.argsort(-np.abs(beta))[:top_k]
    idx = np.sort(idx)
    if (beta[idx] == 0).all():
        return None

    # genotype matrix for LD — load gene_data once
    if gd is None:
        gd = load_gene_data(pop, chrom, gene)
    if gd is None or 'X' not in gd.files:
        return None
    X = np.asarray(gd['X'], dtype=np.float32)
    if X.shape[1] != p:
        return None

    Xk = X[:, idx]
    # Standardize columns (mean 0, var 1) so the value behaves as a correlation
    mu = Xk.mean(axis=0)
    sd = Xk.std(axis=0, ddof=0) + 1e-12
    Z = (Xk - mu) / sd
    n = Z.shape[0]
    C = (Z.T @ Z) / max(n - 1, 1)

    # Build outputs
    test = load_test_results(method, pop, chrom, gene)
    test_r = test.get('test_pearson_r', np.nan) if test else np.nan
    test_r2 = test.get('test_r2', np.nan) if test else np.nan
    test_p  = test.get('test_p_value', np.nan) if test else np.nan
    cv_r2   = test.get('avg_r2_cv', np.nan) if test else np.nan

    varids = [f'chr{chrom}_{int(positions[j])}_{ref[j]}_{alt[j]}_b38' for j in idx]
    w_rows = []
    for k, j in enumerate(idx):
        if beta[j] == 0:
            continue
        w_rows.append((gene, varids[k], varids[k], str(ref[j]), str(alt[j]), float(beta[j])))

    cov_rows = []
    for ai in range(len(idx)):
        for bi in range(ai, len(idx)):
            cov_rows.append((gene, varids[ai], varids[bi], float(C[ai, bi])))

    extra = (gene, gene, 'protein_coding', len(w_rows),
             f'{test_r2:.6f}' if np.isfinite(test_r2) else None,
             f'{test_p:.6e}'  if np.isfinite(test_p)  else None,
             None)
    return w_rows, cov_rows, extra


def load_cv_table(method, pop, chrom):
    """Return {gene_id: cv_r2}. For bsBSLMM, the per-chr finalized CSV has
    cv_mean_r2 per gene; for BSLMM, per-gene test JSON's avg_r2_cv field is
    correct, so this returns None (signal caller to fall back per-gene).
    """
    if method != 'bsbslmm':
        return None
    import pandas as pd
    p = f'{PROJECT_ROOT}/results/los_{pop}/bsbslmm_chr{chrom}.csv'
    if not os.path.exists(p):
        return {}
    df = pd.read_csv(p, usecols=['gene_id', 'cv_mean_r2'])
    return dict(zip(df['gene_id'], df['cv_mean_r2']))


def export_predictdb(method, pop, top_k, chrs, cv_gate, out_dir):
    db_path  = f'{out_dir}/los_{pop}_{method}.db'
    cov_path = f'{out_dir}/los_{pop}_{method}.txt.gz'
    if os.path.exists(db_path):
        os.remove(db_path)
    if os.path.exists(cov_path):
        os.remove(cov_path)

    db = sqlite3.connect(db_path)
    db.execute('''CREATE TABLE weights (
        gene TEXT, rsid TEXT, varID TEXT,
        ref_allele TEXT, eff_allele TEXT, weight REAL)''')
    db.execute('''CREATE TABLE extra (
        gene TEXT, genename TEXT, gene_type TEXT,
        "n.snps.in.model" INTEGER,
        "pred.perf.R2" TEXT, "pred.perf.pval" TEXT, "pred.perf.qval" TEXT)''')

    cov_fh = gzip.open(cov_path, 'wt')
    cov_fh.write('GENE RSID1 RSID2 VALUE\n')

    total_genes = 0
    total_w = 0
    total_cov = 0
    for chrom in chrs:
        genes = discover_genes(method, pop, chrom)
        cv_table = load_cv_table(method, pop, chrom)
        per_chr = 0
        for gene in genes:
            test = load_test_results(method, pop, chrom, gene)
            if test is None:
                continue
            if cv_table is not None:
                cv_r2 = cv_table.get(gene)
            else:
                cv_r2 = test.get('avg_r2_cv')
            if cv_r2 is None or not np.isfinite(cv_r2) or cv_r2 < cv_gate:
                continue
            res = build_one(method, pop, chrom, gene, top_k)
            if res is None:
                continue
            w_rows, cov_rows, extra = res
            if not w_rows:
                continue
            db.executemany('INSERT INTO weights VALUES (?,?,?,?,?,?)', w_rows)
            db.execute('INSERT INTO extra VALUES (?,?,?,?,?,?,?)', extra)
            for c in cov_rows:
                cov_fh.write(f'{c[0]} {c[1]} {c[2]} {c[3]:.6g}\n')
            total_genes += 1
            total_w += len(w_rows)
            total_cov += len(cov_rows)
            per_chr += 1
        print(f'  [{method} {pop}] chr{chrom}: {per_chr} genes exported', flush=True)

    db.execute('CREATE INDEX weights_gene ON weights (gene)')
    db.commit()
    db.close()
    cov_fh.close()
    print(f'  -> {db_path} ({total_genes} genes, {total_w} weights)')
    print(f'  -> {cov_path} ({total_cov} cov entries)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pops', default='CA,AA')
    ap.add_argument('--methods', default='bsbslmm,bslmm')
    ap.add_argument('--chrs', default=','.join(str(i) for i in range(1, 23)))
    ap.add_argument('--top_k', type=int, default=100)
    ap.add_argument('--cv_gate', type=float, default=0.01)
    args = ap.parse_args()

    pops = [p.strip() for p in args.pops.split(',') if p.strip()]
    methods = [m.strip() for m in args.methods.split(',') if m.strip()]
    chrs = [int(c) for c in args.chrs.split(',') if c.strip()]

    out_dir = f'{PROJECT_ROOT}/results/predictdb_los'
    os.makedirs(out_dir, exist_ok=True)

    for pop in pops:
        for method in methods:
            print(f'=== Exporting predictdb: pop={pop} method={method} (top_k={args.top_k}) ===',
                  flush=True)
            export_predictdb(method, pop, args.top_k, chrs, args.cv_gate, out_dir)


if __name__ == '__main__':
    main()
