#!/usr/bin/env python3
"""LOS step 06 — stratified head-to-head bsBSLMM vs BSLMM.

Reads results/los_{POP}/analysis_panel/panel_long.csv and stratifies the
paired test_r delta (bsBSLMM - BSLMM) by:
  - chromosome (1..22)
  - cv_r2 quartile (gene-level heritability proxy)
  - test_r magnitude bands (overall well-predicted vs marginal)

Outputs per pop (results/los_{POP}/analysis_stratified/):
  stratified_by_chrom.csv
  stratified_by_cv_r2_quartile.csv
  stratified_by_test_r_band.csv
  stratified_report.md
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PROJECT_ROOT = os.environ.get(
    'PROJECT_ROOT', '/path/to/bsBSLMM')

CV_GATE = 0.01


def paired_delta(bb, bs):
    """Return shared-gene H2H stats."""
    mer = bb.merge(bs, on='gene_id', suffixes=('_bb', '_bs'))
    if len(mer) < 5:
        return None
    d = mer['test_r_bb'] - mer['test_r_bs']
    if (d != 0).any():
        _, p = wilcoxon(d)
    else:
        p = np.nan
    return {
        'n': len(mer),
        'mean_bb': float(mer['test_r_bb'].mean()),
        'mean_bs': float(mer['test_r_bs'].mean()),
        'mean_delta': float(d.mean()),
        'bb_wins_pct': float((d > 0).mean() * 100),
        'wilcoxon_p': float(p) if not np.isnan(p) else np.nan,
    }


def stratify(long_df, group_col):
    """Returns one row per group with H2H stats."""
    rows = []
    for g, sub in long_df.groupby(group_col):
        bb = sub[(sub['method'] == 'bsBSLMM') & sub['cv_pass'] & sub['test_eval']][['gene_id', 'test_r']]
        bs = sub[(sub['method'] == 'BSLMM')   & sub['cv_pass'] & sub['test_eval']][['gene_id', 'test_r']]
        r = paired_delta(bb, bs)
        if r is None:
            continue
        row = {group_col: g, **r}
        rows.append(row)
    return pd.DataFrame(rows)


def stratify_by_quartile(long_df):
    """Quartile bins by bsBSLMM cv_r2 among shared cv_pass genes."""
    bb = long_df[(long_df['method'] == 'bsBSLMM') & long_df['cv_pass'] & long_df['test_eval']][
        ['gene_id', 'cv_r2', 'test_r']]
    bs = long_df[(long_df['method'] == 'BSLMM')   & long_df['cv_pass'] & long_df['test_eval']][
        ['gene_id', 'test_r']]
    mer = bb.merge(bs, on='gene_id', suffixes=('_bb', '_bs'))
    if len(mer) < 8:
        return pd.DataFrame()
    qs = mer['cv_r2'].quantile([0.25, 0.5, 0.75]).values
    def bucket(x):
        if x < qs[0]: return 'Q1'
        if x < qs[1]: return 'Q2'
        if x < qs[2]: return 'Q3'
        return 'Q4'
    mer['quartile'] = mer['cv_r2'].apply(bucket)
    rows = []
    for q, sub in mer.groupby('quartile'):
        d = sub['test_r_bb'] - sub['test_r_bs']
        _, p = wilcoxon(d) if (d != 0).any() else (np.nan, np.nan)
        rows.append({
            'quartile': q, 'n': len(sub),
            'cv_r2_low': float(sub['cv_r2'].min()),
            'cv_r2_high': float(sub['cv_r2'].max()),
            'mean_delta': float(d.mean()),
            'bb_wins_pct': float((d > 0).mean() * 100),
            'wilcoxon_p': float(p) if not np.isnan(p) else np.nan,
        })
    return pd.DataFrame(rows).sort_values('quartile')


def stratify_by_test_r_band(long_df):
    """Bin by the *better-of-two* test_r."""
    bb = long_df[(long_df['method'] == 'bsBSLMM') & long_df['cv_pass'] & long_df['test_eval']][
        ['gene_id', 'test_r']]
    bs = long_df[(long_df['method'] == 'BSLMM')   & long_df['cv_pass'] & long_df['test_eval']][
        ['gene_id', 'test_r']]
    mer = bb.merge(bs, on='gene_id', suffixes=('_bb', '_bs'))
    mer['best_r'] = mer[['test_r_bb', 'test_r_bs']].max(axis=1)
    bands = [(-1, 0.1, '<0.1'), (0.1, 0.2, '0.1-0.2'),
             (0.2, 0.3, '0.2-0.3'), (0.3, 0.4, '0.3-0.4'),
             (0.4, 0.5, '0.4-0.5'), (0.5, 1.01, '>0.5')]
    rows = []
    for lo, hi, label in bands:
        sub = mer[(mer['best_r'] >= lo) & (mer['best_r'] < hi)]
        if len(sub) < 5:
            continue
        d = sub['test_r_bb'] - sub['test_r_bs']
        _, p = wilcoxon(d) if (d != 0).any() else (np.nan, np.nan)
        rows.append({
            'band': label, 'n': len(sub),
            'mean_bb': float(sub['test_r_bb'].mean()),
            'mean_bs': float(sub['test_r_bs'].mean()),
            'mean_delta': float(d.mean()),
            'bb_wins_pct': float((d > 0).mean() * 100),
            'wilcoxon_p': float(p) if not np.isnan(p) else np.nan,
        })
    return pd.DataFrame(rows)


def df_to_md(df):
    cols = list(df.columns)
    sep = '|' + '|'.join(['---'] * len(cols)) + '|'
    head = '|' + '|'.join(str(c) for c in cols) + '|'
    body = []
    for _, row in df.iterrows():
        body.append('|' + '|'.join(
            f'{v:.4g}' if isinstance(v, float) else str(v) for v in row) + '|')
    return '\n'.join([head, sep] + body)


def write_md(by_chr, by_q, by_band, out_md, pop):
    lines = [f'# LOS stratified H2H — pop={pop}', '',
             '**bsBSLMM vs BSLMM, paired on shared CV-pass + test-evaluable genes.** Δ > 0 means bsBSLMM > BSLMM.', '']
    if not by_chr.empty:
        lines += ['## By chromosome', '', df_to_md(by_chr), '']
    if not by_q.empty:
        lines += ['## By bsBSLMM cv_r² quartile', '', df_to_md(by_q), '']
    if not by_band.empty:
        lines += ['## By best-of-two test_r band', '', df_to_md(by_band), '']
    with open(out_md, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pops', default='CA,AA')
    args = ap.parse_args()

    for pop in [p.strip() for p in args.pops.split(',') if p.strip()]:
        p = f'{PROJECT_ROOT}/results/los_{pop}/analysis_panel/panel_long.csv'
        if not os.path.exists(p):
            print(f'  WARN: missing {p}; skipping pop={pop}')
            continue
        long_df = pd.read_csv(p)
        print(f'  loaded {len(long_df)} rows for pop={pop}', flush=True)

        out_dir = f'{PROJECT_ROOT}/results/los_{pop}/analysis_stratified'
        os.makedirs(out_dir, exist_ok=True)

        by_chr = stratify(long_df, 'chrom')
        by_chr.to_csv(f'{out_dir}/stratified_by_chrom.csv', index=False)

        by_q = stratify_by_quartile(long_df)
        by_q.to_csv(f'{out_dir}/stratified_by_cv_r2_quartile.csv', index=False)

        by_band = stratify_by_test_r_band(long_df)
        by_band.to_csv(f'{out_dir}/stratified_by_test_r_band.csv', index=False)

        write_md(by_chr, by_q, by_band, f'{out_dir}/stratified_report.md', pop)
        print(f'  -> {out_dir}/')


if __name__ == '__main__':
    main()
