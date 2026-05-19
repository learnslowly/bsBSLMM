#!/usr/bin/env python3
"""Stratified head-to-head: bsBSLMM vs BSLMM on shared CV-passing genes
genome-wide, stratified by within-block LD strength, p (#cis-SNPs), and #blocks.

Reads:
  results/benchmark_G/analysis_panel/panel_long.csv  (per-gene cv_r, test_r per method)
  data/real_G/chr{C}/<gene>/gene_info.json               (per-gene metadata)

Writes:
  results/benchmark_G/analysis_panel/stratified_h2h.md

Optional: --test_r_threshold 0.4 adds the dual gate (cv_r²≥0.01 AND test_r>T)
and writes to analysis_panel_t40/stratified_h2h.md.
"""
import argparse, json, glob, os, sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bsbslmm.paths import panel_long_csv, gene_data_dir, analysis_dir

ap = argparse.ArgumentParser()
ap.add_argument('--test_r_threshold', type=float, default=None,
                help='Optional held-out test_r gate for the dual gate.')
args = ap.parse_args()

PANEL_CHRS = list(range(1, 23))
CV_THRESHOLD = 0.01  # cv_r² ≥ 0.01 → |cv_r| ≥ 0.1; matches TIGAR paper (Nagpal 2019)
TR_T = args.test_r_threshold

# Load per-gene metadata across all autosomes
meta_rows = []
for chrom in PANEL_CHRS:
    for f in glob.glob(str(gene_data_dir(chrom) / '*' / 'gene_info.json')):
        try:
            d = json.load(open(f))
            meta_rows.append({
                'gene_id': d['gene_id'],
                'chrom': chrom,
                'p': d.get('p'),
                'n_blocks': d.get('n_blocks'),
                'mean_within_block_ld': d.get('mean_within_block_ld'),
                'gene_start': d.get('gene_start'),
                'gene_end': d.get('gene_end'),
            })
        except Exception:
            pass
meta = pd.DataFrame(meta_rows)
meta['gene_window_size'] = meta['gene_end'] - meta['gene_start']

# Load panel_long. With --test_r_threshold, prefer the dual-gate panel_long
# in analysis_panel_t{NN}/, fall back to the canonical CV-only one.
if TR_T is not None:
    suffix = f'_t{int(TR_T*100):02d}'
    pl_path = str(panel_long_csv()).replace('analysis_panel', f'analysis_panel{suffix}')
    if not os.path.exists(pl_path):
        pl_path = panel_long_csv()  # fall back if dual-gate panel hasn't been run
else:
    pl_path = panel_long_csv()
panel = pd.read_csv(pl_path)
# Wide form: bsBSLMM_test_r and BSLMM_test_r columns
bs = panel[panel.method == 'bsBSLMM'].rename(
    columns={'cv_r': 'bsbslmm_cv_r', 'test_r': 'bsbslmm_test_r'})
bl = panel[panel.method == 'BSLMM'].rename(
    columns={'cv_r': 'bslmm_cv_r', 'test_r': 'bslmm_test_r'})
m = bs[['gene_id', 'bsbslmm_cv_r', 'bsbslmm_test_r']].merge(
    bl[['gene_id', 'bslmm_cv_r', 'bslmm_test_r']], on='gene_id', how='outer')
m = m.merge(meta, on='gene_id', how='left')
m = m.dropna(subset=['p', 'n_blocks', 'mean_within_block_ld'])

# Both-pass mask. With dual gate, also require test_r > TR_T for both methods.
both_cv = (m.bsbslmm_cv_r ** 2 >= CV_THRESHOLD) & (m.bslmm_cv_r ** 2 >= CV_THRESHOLD)
both_te = m.bsbslmm_test_r.notna() & m.bslmm_test_r.notna()
m['both_pass'] = both_cv & both_te
if TR_T is not None:
    m['both_pass'] = m['both_pass'] & (m.bsbslmm_test_r > TR_T) & (m.bslmm_test_r > TR_T)

shared = m[m.both_pass].copy()
print(f'Total panel genes: {len(m)}')
print(f'Shared CV-passing (bsBSLMM ∩ BSLMM): {len(shared)}')

shared['delta_test_r'] = shared.bsbslmm_test_r - shared.bslmm_test_r


def stratify_table(df, var, label):
    """Compute stratified H2H by tertile of var."""
    df = df.copy()
    q1, q2 = df[var].quantile([1/3, 2/3])
    df['stratum'] = pd.cut(df[var],
                           bins=[-np.inf, q1, q2, np.inf],
                           labels=['T1_low', 'T2_mid', 'T3_high'])
    rows = []
    for stratum, grp in df.groupby('stratum', observed=True):
        if len(grp) == 0:
            continue
        wins = (grp.delta_test_r > 0).sum()
        n = len(grp)
        try:
            _, p = wilcoxon(grp.bsbslmm_test_r, grp.bslmm_test_r,
                            zero_method='zsplit', alternative='greater')
        except Exception:
            p = np.nan
        rows.append({
            'stratum': stratum,
            f'cutoffs ({var})': f'≤ {q1:.3f}' if stratum == 'T1_low'
            else (f'> {q2:.3f}' if stratum == 'T3_high'
                  else f'({q1:.3f}, {q2:.3f}]'),
            'n': n,
            'wins': f'{wins} ({100 * wins / n:.1f}%)',
            'mean Δ test_r': f'{grp.delta_test_r.mean():+.4f}',
            'Wilcoxon p': f'{p:.2e}' if pd.notna(p) else '-'
        })
    return pd.DataFrame(rows)


tables = []
for var, label in [
    ('mean_within_block_ld', 'Within-block LD strength (mean |r|)'),
    ('p', 'Number of cis-SNPs (p)'),
    ('n_blocks', 'Number of LD blocks'),
    ('gene_window_size', 'Gene-window size (bp)'),
]:
    print(f'\n=== Stratified by {label} ===')
    t = stratify_table(shared, var, label)
    print(t.to_string(index=False))
    tables.append((label, t))

# Markdown report
adir = str(analysis_dir('panel'))
if TR_T is not None:
    adir = adir.replace('analysis_panel', f'analysis_panel_t{int(TR_T*100):02d}')
    os.makedirs(adir, exist_ok=True)
out = os.path.join(adir, 'stratified_h2h.md')
gate_str = f'cv-r² ≥ {CV_THRESHOLD} for both methods'
if TR_T is not None:
    gate_str += f' AND test_r > {TR_T}'
with open(out, 'w') as fp:
    fp.write('# Stratified head-to-head: bsBSLMM vs BSLMM\n\n')
    fp.write(f'Chromosomes: {{{",".join(map(str, PANEL_CHRS))}}}; '
             f'{gate_str}; '
             f'paired Wilcoxon (one-sided, bsBSLMM > BSLMM).\n\n')
    fp.write(f'Shared CV-passing genes: **{len(shared)}**\n\n')
    for label, t in tables:
        fp.write(f'## By {label}\n\n')
        fp.write('| stratum | cutoff | n | bsBSLMM wins | mean Δ test_r | Wilcoxon p |\n')
        fp.write('|---|---|---:|---:|---:|---:|\n')
        for _, r in t.iterrows():
            fp.write(f'| {r.stratum} | {r[t.columns[1]]} | {r.n} | {r.wins} | '
                     f'{r["mean Δ test_r"]} | {r["Wilcoxon p"]} |\n')
        fp.write('\n')
print(f'\nWrote {out}')
