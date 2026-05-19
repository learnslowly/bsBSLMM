#!/usr/bin/env python3
"""Per-chromosome bsBSLMM finalize summary (no BSLMM cache needed).

Reads merged CV CSV + per-gene test_results.json + gene metadata, writes
benchmark_report.txt with yield, mean/median test_r, threshold counts,
LD- and #SNPs-stratified means, and top-10 genes.
"""
import argparse, json, glob, os, sys
import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--chr', type=int, required=True)
    ap.add_argument('--cv_csv', required=True)
    ap.add_argument('--test_dir', required=True)
    ap.add_argument('--data_dir', default='data/real_G')
    ap.add_argument('--analysis_dir', required=True)
    ap.add_argument('--cv_threshold', type=float, default=0.01)
    ap.add_argument('--label', default=None)
    args = ap.parse_args()

    label = args.label or f'bsBSLMM-MCMC chr{args.chr}'
    cv = pd.read_csv(args.cv_csv)
    cv_col = 'cv_mean_r2' if 'cv_mean_r2' in cv.columns else 'cv_r2'

    test_rows = []
    for f in glob.glob(os.path.join(args.test_dir, f'chr{args.chr}', '*',
                                    'test_results.json')):
        try:
            d = json.load(open(f))
            if d.get('status') == 'success':
                test_rows.append({
                    'gene_id': d.get('gene_id') or os.path.basename(os.path.dirname(f)),
                    'test_r': d.get('test_pearson_r',
                                    d.get('pearson_r', d.get('r', 0.0))),
                })
        except Exception:
            pass
    test_df = pd.DataFrame(test_rows)
    df = cv.merge(test_df, on='gene_id', how='left')

    meta_rows = []
    for f in glob.glob(os.path.join(args.data_dir, f'chr{args.chr}', '*',
                                    'gene_info.json')):
        try:
            d = json.load(open(f))
            meta_rows.append({
                'gene_id': d['gene_id'], 'p': d['p'],
                'avg_ld': d.get('mean_within_block_ld', 0.0),
                'n_blocks': d.get('n_blocks', 0),
            })
        except Exception:
            pass
    meta = pd.DataFrame(meta_rows)
    df = df.merge(meta, on='gene_id', how='left')

    passed = df[(df[cv_col] >= args.cv_threshold) & df['test_r'].notna()].copy()
    total = len(df)
    yield_n = len(passed)

    R = []
    def w(s):
        print(s); R.append(s)

    w('=' * 70)
    w(f'{label} — production test cohort')
    w('=' * 70)
    w('')
    w(f'Total genes evaluated: {total}')
    w(f'Yield (cv_r2 >= {args.cv_threshold} AND test_r available): {yield_n}/{total}')
    w(f'Yield (cv_r2 >= {args.cv_threshold}): {(df[cv_col] >= args.cv_threshold).sum()}/{total}')

    if yield_n:
        tr = passed['test_r']
        w(f'Mean test_r:   {tr.mean():.4f}')
        w(f'Median test_r: {tr.median():.4f}')
        w(f'r > 0.3: {(tr > 0.3).sum()}')
        w(f'r > 0.5: {(tr > 0.5).sum()}')
        w(f'r > 0.7: {(tr > 0.7).sum()}')
        if 'avg_ld' in passed.columns and not passed['avg_ld'].isna().all():
            passed['avg_ld_q'] = pd.qcut(
                passed['avg_ld'], 3,
                labels=['T1_low', 'T2_mid', 'T3_high'], duplicates='drop')
            w('')
            w('Stratified mean test_r by within-block LD:')
            for q in ['T1_low', 'T2_mid', 'T3_high']:
                sub = passed[passed['avg_ld_q'] == q]
                if len(sub):
                    w(f'  {q}: {sub["test_r"].mean():.4f} (n={len(sub)})')
        if 'p' in passed.columns and not passed['p'].isna().all():
            passed['p_q'] = pd.qcut(
                passed['p'], 3,
                labels=['T1_low', 'T2_mid', 'T3_high'], duplicates='drop')
            w('Stratified mean test_r by #SNPs:')
            for q in ['T1_low', 'T2_mid', 'T3_high']:
                sub = passed[passed['p_q'] == q]
                if len(sub):
                    w(f'  {q}: {sub["test_r"].mean():.4f} (n={len(sub)})')

        w('')
        w('Top-10 genes by test_r:')
        top = passed.nlargest(10, 'test_r')
        for _, row in top.iterrows():
            w(f'  {row["gene_id"]:<22s} cv_r2={row[cv_col]:.3f} '
              f'test_r={row["test_r"]:+.3f} p={int(row["p"]):>5d} '
              f'ld={row["avg_ld"]:.3f} blocks={int(row["n_blocks"])}')

    os.makedirs(args.analysis_dir, exist_ok=True)
    with open(os.path.join(args.analysis_dir, 'benchmark_report.txt'), 'w') as f:
        f.write('\n'.join(R) + '\n')


if __name__ == '__main__':
    main()
