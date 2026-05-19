#!/usr/bin/env python3
"""Merge per-task simulation chunk CSVs into the canonical sim_long.csv.

Run after job/simulation.batch (array job) completes:
    python scripts/merge_sim_chunks.py
"""
import glob, os, sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bsbslmm.paths import analysis_dir

ROOT = str(analysis_dir('simulation'))
chunks = sorted(glob.glob(f'{ROOT}/chunks/sim_long_chunk*.csv'))
if not chunks:
    print(f'No chunks found under {ROOT}/chunks/')
    raise SystemExit(1)

dfs = []
for f in chunks:
    try:
        d = pd.read_csv(f)
        if len(d):
            dfs.append(d)
    except Exception as e:
        print(f'  skip {os.path.basename(f)}: {e}')

if not dfs:
    print('No chunk had any rows.')
    raise SystemExit(1)

merged = pd.concat(dfs, ignore_index=True).drop_duplicates(
    subset=['gene_id', 'scenario', 'method'], keep='last')
out = f'{ROOT}/sim_long.csv'
merged.to_csv(out, index=False)
print(f'Wrote {out}: {len(merged)} rows from {len(chunks)} chunks')

# Optional: per-method × scenario summary table
print('\n=== Mean cv_r by scenario × method ===')
print(merged.pivot_table(index='scenario', columns='method',
                         values='cv_r', aggfunc='mean').round(4).to_string())
print('\n=== Mean β recovery (corr with truth) by scenario × method ===')
print(merged.pivot_table(index='scenario', columns='method',
                         values='beta_corr', aggfunc='mean').round(4).to_string())
