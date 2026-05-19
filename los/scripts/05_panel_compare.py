#!/usr/bin/env python3
"""LOS panel_compare: bsBSLMM vs BSLMM per-gene CV + test r in long form.

Inputs per population (POP in {CA, AA}):
  - bsBSLMM CV  : results/los_{POP}/bsbslmm_chr{N}.csv (cols: gene_id, cv_avg_r, cv_mean_r2, ...)
  - bsBSLMM test: results/los_{POP}/bsbslmm_test_chr{N}/chr{N}/{GENE}/test_results.json
  - BSLMM CV    : results/los_{POP}/bslmm_cv/chr{N}/{GENE}/cv_results.json
  - BSLMM test  : results/los_{POP}/bslmm_test/chr{N}/{GENE}/test_results.json

Outputs (results/los_{POP}/analysis_panel/):
  panel_long.csv      — (method, pop, chrom, gene_id, cv_r, cv_r2, test_r, cv_pass, test_eval)
  benchmark_report.md — per-pop yield + mean test_r + paired Wilcoxon H2H bsBSLMM vs BSLMM

Combined output (results/analysis_panel_los/):
  panel_long_all.csv  — union across pops
  cross_pop_report.md — yield/H2H per pop side-by-side
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PROJECT_ROOT = os.environ.get(
    'PROJECT_ROOT', '/path/to/bsBSLMM')
CHRS = list(range(1, 23))
CV_GATE = 0.01            # cv_r²  ≥ 0.01
TEST_GATES = [0.1, 0.2, 0.3]  # |test_r| bars for yield sweep


def load_bsbslmm_cv(pop, chrom):
    """Return DataFrame[gene_id, cv_r, cv_r2] from the finalized chunk CSV."""
    p = f'{PROJECT_ROOT}/results/los_{pop}/bsbslmm_chr{chrom}.csv'
    if not os.path.exists(p):
        return pd.DataFrame(columns=['gene_id', 'cv_r', 'cv_r2'])
    df = pd.read_csv(p, usecols=['gene_id', 'cv_avg_r', 'cv_mean_r2'])
    df = df.rename(columns={'cv_avg_r': 'cv_r', 'cv_mean_r2': 'cv_r2'})
    return df


def load_bsbslmm_test(pop, chrom):
    """Return DataFrame[gene_id, test_r] from per-gene test JSONs."""
    root = f'{PROJECT_ROOT}/results/los_{pop}/bsbslmm_test_chr{chrom}/chr{chrom}'
    rows = []
    for f in glob.glob(os.path.join(root, '*', 'test_results.json')):
        try:
            d = json.load(open(f))
            if d.get('status') != 'success':
                continue
            gid = d.get('gene_id') or os.path.basename(os.path.dirname(f))
            r = d.get('test_pearson_r')
            if r is not None and not np.isnan(r):
                rows.append((gid, float(r)))
        except Exception:
            pass
    return pd.DataFrame(rows, columns=['gene_id', 'test_r'])


def load_bslmm_cv(pop, chrom):
    """Return DataFrame[gene_id, cv_r, cv_r2] from per-gene cv_results.json."""
    root = f'{PROJECT_ROOT}/results/los_{pop}/bslmm_cv/chr{chrom}'
    rows = []
    for f in glob.glob(os.path.join(root, '*', 'cv_results.json')):
        try:
            d = json.load(open(f))
            gid = d.get('gene_id') or os.path.basename(os.path.dirname(f))
            r = d.get('avg_r_cv', np.nan)
            r2 = d.get('avg_r2_cv', np.nan)
            if r is not None and not np.isnan(r):
                rows.append((gid, float(r), float(r2)))
        except Exception:
            pass
    return pd.DataFrame(rows, columns=['gene_id', 'cv_r', 'cv_r2'])


def load_bslmm_test(pop, chrom):
    root = f'{PROJECT_ROOT}/results/los_{pop}/bslmm_test/chr{chrom}'
    rows = []
    for f in glob.glob(os.path.join(root, '*', 'test_results.json')):
        try:
            d = json.load(open(f))
            if d.get('status') != 'success':
                continue
            gid = d.get('gene_id') or os.path.basename(os.path.dirname(f))
            r = d.get('test_pearson_r')
            if r is not None and not np.isnan(r):
                rows.append((gid, float(r)))
        except Exception:
            pass
    return pd.DataFrame(rows, columns=['gene_id', 'test_r'])


def build_long(pop):
    frames = []
    for chrom in CHRS:
        bb_cv  = load_bsbslmm_cv(pop, chrom)
        bb_te  = load_bsbslmm_test(pop, chrom)
        bb = bb_cv.merge(bb_te, on='gene_id', how='left')
        bb['method'] = 'bsBSLMM'
        bb['chrom']  = chrom
        bb['pop']    = pop

        bs_cv = load_bslmm_cv(pop, chrom)
        bs_te = load_bslmm_test(pop, chrom)
        bs = bs_cv.merge(bs_te, on='gene_id', how='left')
        bs['method'] = 'BSLMM'
        bs['chrom']  = chrom
        bs['pop']    = pop

        frames.append(bb); frames.append(bs)
        print(f'  {pop} chr{chrom}: bsBSLMM={len(bb)} (test={bb["test_r"].notna().sum()}) | '
              f'BSLMM={len(bs)} (test={bs["test_r"].notna().sum()})', flush=True)

    out = pd.concat(frames, ignore_index=True)
    out['cv_pass']   = out['cv_r2'].fillna(-np.inf) >= CV_GATE
    out['test_eval'] = out['test_r'].notna()
    out = out[['method', 'pop', 'chrom', 'gene_id', 'cv_r', 'cv_r2',
               'test_r', 'cv_pass', 'test_eval']]
    return out


def yield_table(long_df, pop):
    """Yield: count of cv_pass genes, then count passing each test_r bar (∩ cv_pass)."""
    sub = long_df[long_df['pop'] == pop]
    rows = []
    for m in ('bsBSLMM', 'BSLMM'):
        s = sub[sub['method'] == m]
        cvp = s['cv_pass'].sum()
        s_eval = s[s['cv_pass'] & s['test_eval']]
        row = {'method': m, 'cv_pass_n': int(cvp),
               'test_eval_n': int(len(s_eval)),
               'mean_test_r_cvpass': float(s_eval['test_r'].mean()) if len(s_eval) else np.nan}
        for g in TEST_GATES:
            row[f'cv∩test>{g}'] = int((s_eval['test_r'] > g).sum())
        rows.append(row)
    return pd.DataFrame(rows).set_index('method')


def h2h_table(long_df, pop):
    """Paired Wilcoxon bsBSLMM vs BSLMM on shared cv_pass + test_eval genes."""
    sub = long_df[long_df['pop'] == pop]
    bb = sub[(sub['method'] == 'bsBSLMM') & sub['cv_pass'] & sub['test_eval']][['gene_id', 'test_r']]
    bs = sub[(sub['method'] == 'BSLMM')   & sub['cv_pass'] & sub['test_eval']][['gene_id', 'test_r']]
    mer = bb.merge(bs, on='gene_id', suffixes=('_bb', '_bs'))
    if len(mer) < 5:
        return {'n_shared': len(mer)}
    d = mer['test_r_bb'] - mer['test_r_bs']
    stat, p = wilcoxon(d) if (d != 0).any() else (np.nan, np.nan)
    return {
        'n_shared': len(mer),
        'mean_bsBSLMM': float(mer['test_r_bb'].mean()),
        'mean_BSLMM':   float(mer['test_r_bs'].mean()),
        'mean_delta':   float(d.mean()),
        'bsBSLMM_wins_pct': float((d > 0).mean() * 100),
        'wilcoxon_p': float(p),
    }


def df_to_md(df):
    """Plain markdown table — tabulate-free."""
    cols = list(df.reset_index().columns)
    sep = '|' + '|'.join(['---'] * len(cols)) + '|'
    head = '|' + '|'.join(str(c) for c in cols) + '|'
    body = []
    for _, row in df.reset_index().iterrows():
        body.append('|' + '|'.join(
            f'{v:.4g}' if isinstance(v, float) else str(v) for v in row) + '|')
    return '\n'.join([head, sep] + body)


def write_report(long_df, pop, out_md):
    yt = yield_table(long_df, pop)
    h  = h2h_table(long_df, pop)
    lines = []
    lines.append(f'# LOS panel_compare report — pop={pop}')
    lines.append('')
    lines.append('## Yield (CV gate cv_r² ≥ 0.01)')
    lines.append('')
    lines.append(df_to_md(yt))
    lines.append('')
    lines.append('## H2H — bsBSLMM vs BSLMM on shared CV-pass + test-evaluable genes')
    lines.append('')
    for k, v in h.items():
        lines.append(f'- **{k}**: {v}')
    with open(out_md, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def write_cross_report(long_df, out_md):
    lines = ['# LOS panel_compare — cross-population', '']
    for pop in ('CA', 'AA'):
        yt = yield_table(long_df, pop)
        h  = h2h_table(long_df, pop)
        lines.append(f'## pop = {pop}')
        lines.append('')
        lines.append('### Yield')
        lines.append('')
        lines.append(df_to_md(yt))
        lines.append('')
        lines.append('### H2H bsBSLMM vs BSLMM')
        lines.append('')
        for k, v in h.items():
            lines.append(f'- **{k}**: {v}')
        lines.append('')
    with open(out_md, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pops', default='CA,AA')
    args = ap.parse_args()
    pops = [p.strip() for p in args.pops.split(',') if p.strip()]

    all_frames = []
    for pop in pops:
        print(f'=== Building long panel for pop={pop} ===', flush=True)
        long = build_long(pop)
        out_dir = f'{PROJECT_ROOT}/results/los_{pop}/analysis_panel'
        os.makedirs(out_dir, exist_ok=True)
        long.to_csv(f'{out_dir}/panel_long.csv', index=False)
        write_report(long, pop, f'{out_dir}/benchmark_report.md')
        print(f'  -> {out_dir}/panel_long.csv ({len(long)} rows)')
        all_frames.append(long)

    if len(all_frames) > 1:
        combined = pd.concat(all_frames, ignore_index=True)
        comb_dir = f'{PROJECT_ROOT}/results/analysis_panel_los'
        os.makedirs(comb_dir, exist_ok=True)
        combined.to_csv(f'{comb_dir}/panel_long_all.csv', index=False)
        write_cross_report(combined, f'{comb_dir}/cross_pop_report.md')
        print(f'  -> {comb_dir}/panel_long_all.csv ({len(combined)} rows)')


if __name__ == '__main__':
    main()
