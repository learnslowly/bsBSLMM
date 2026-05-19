#!/usr/bin/env python3
"""LOS step 12 — preranked GSEA on S-PrediXcan z-scores.

For each (pop ∈ {CA,AA}, method ∈ {bsbslmm,bslmm}) S-PrediXcan output,
rank genes by signed z (= effect / SE) and run GSEA prerank against:
  - MSigDB Hallmark
  - MSigDB C5 GO_BP (Biological Process)
  - Custom BMD target sets (Morris-BMD, BMD-TWAS-coloc, LOS-SV-BMD-combined)

Outputs (results/gsea_los/{POP}_{METHOD}/):
  hallmark.csv, gobp.csv, custom.csv
  hallmark.pdf, gobp_top20.pdf (top-N pathway bar plots)
"""
import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
import gseapy as gp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = os.environ.get(
    'PROJECT_ROOT', '/path/to/bsBSLMM')


CUSTOM_SETS = {
    'G_Morris-BMD':        f'{PROJECT_ROOT}/data/enrichment/morris2019_supp_genes/G_Morris-BMD.txt',
    'G_BMD-TWAS-coloc':    f'{PROJECT_ROOT}/data/enrichment/albarghouthi2022_twas_coloc/G_BMD-TWAS-coloc.txt',
    'G_LOS-SV-BMD-combined': f'{PROJECT_ROOT}/data/enrichment/su2024_los_sv_bmd/G_LOS-SV-BMD_combined.txt',
    'G_LOS-SV-TWAS':       f'{PROJECT_ROOT}/data/enrichment/su2024_los_sv_bmd/G_LOS-SV-TWAS.txt',
}


def read_gene_list(path):
    """Read symbols from a target-set file. Skip blank / parse-junk lines."""
    out = set()
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for ln in f:
            tok = ln.strip().split()
            if not tok:
                continue
            sym = tok[0]
            # crude filter for the noise rows like "(NA", "3)", "<", etc.
            if any(c in sym for c in '()<>') or not sym.isupper() or len(sym) < 2:
                continue
            out.add(sym)
    return out


def build_ensg_symbol_map():
    """Return dict[stripped_ENSG] -> symbol from the persistent step-11 TSV."""
    map_path = f'{PROJECT_ROOT}/results/enrichment_los/ensg2symbol.tsv'
    if not os.path.exists(map_path):
        return {}
    out = {}
    with open(map_path) as f:
        next(f, None)  # header
        for ln in f:
            tok = ln.rstrip('\n').split('\t')
            if len(tok) >= 2:
                out[tok[0]] = tok[1]
    return out


def load_rnk(path, ensg2sym):
    """Build signed-z gene rank from a S-PrediXcan output CSV."""
    df = pd.read_csv(path)
    df['symbol'] = df['gene'].map(lambda g: ensg2sym.get(str(g).split('.')[0]))
    df = df.dropna(subset=['symbol'])
    # Use signed zscore if present, else effect/SE, else -sign(beta)*log10(p)
    if 'zscore' in df.columns:
        rnk_col = 'zscore'
    elif 'effect_size' in df.columns and 'pvalue' in df.columns:
        df['_zproxy'] = np.sign(df['effect_size']) * (-np.log10(df['pvalue'].clip(lower=1e-300)))
        rnk_col = '_zproxy'
    else:
        return None
    rnk = (df[['symbol', rnk_col]]
           .dropna()
           .groupby('symbol')[rnk_col]
           .max()  # keep best signed evidence per gene
           .sort_values(ascending=False))
    return rnk


def run_prerank(rnk, gene_sets, out_dir, label):
    if rnk is None or len(rnk) < 50:
        return None
    try:
        res = gp.prerank(rnk=rnk.reset_index().rename(
                            columns={'symbol': 0, rnk.name: 1}),
                         gene_sets=gene_sets,
                         threads=2, permutation_num=1000,
                         min_size=5, max_size=2000,
                         outdir=None, seed=42, verbose=False)
        df = res.res2d.copy()
        df.to_csv(f'{out_dir}/{label}.csv', index=False)
        return df
    except Exception as e:
        print(f'  {label} GSEA failed: {e}')
        return None


def make_bar(top, label, out_path):
    if top is None or len(top) == 0:
        return
    top = top.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 0.3 * len(top) + 1))
    colors = ['#1f77b4' if v > 0 else '#d62728' for v in top['NES']]
    ax.barh(range(len(top)), top['NES'], color=colors)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top['Term'], fontsize=7)
    ax.set_xlabel('NES')
    ax.set_title(f'{label}: top-20 by FDR', fontsize=9)
    ax.axvline(0, color='black', linewidth=0.5)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--spredixcan_dir',
                    default=f'{PROJECT_ROOT}/results/spredixcan_los')
    ap.add_argument('--out_root',
                    default=f'{PROJECT_ROOT}/results/gsea_los')
    args = ap.parse_args()

    os.makedirs(args.out_root, exist_ok=True)
    ensg2sym = build_ensg_symbol_map()
    print(f'ENSG→symbol map: {len(ensg2sym)} entries')

    # Build custom set dict for gseapy
    custom_sets = {name: list(read_gene_list(path))
                   for name, path in CUSTOM_SETS.items()}
    custom_sets = {n: g for n, g in custom_sets.items() if len(g) >= 5}
    print('custom set sizes:', {n: len(g) for n, g in custom_sets.items()})

    pairs = [(pop, m) for pop in ('CA', 'AA') for m in ('bsbslmm', 'bslmm')]
    for pop, method in pairs:
        spx = f'{args.spredixcan_dir}/los_{pop}_{method}_morris_bmd.csv'
        if not os.path.exists(spx):
            print(f'  skip {pop} {method}: no S-PrediXcan output at {spx}')
            continue
        rnk = load_rnk(spx, ensg2sym)
        if rnk is None or len(rnk) < 50:
            print(f'  {pop} {method}: too few ranked genes ({0 if rnk is None else len(rnk)})')
            continue
        out_dir = f'{args.out_root}/{pop}_{method}'
        os.makedirs(out_dir, exist_ok=True)
        print(f'  {pop} {method}: {len(rnk)} ranked genes')

        df_h = run_prerank(rnk, 'MSigDB_Hallmark_2020', out_dir, 'hallmark')
        df_g = run_prerank(rnk, 'GO_Biological_Process_2021', out_dir, 'gobp')
        df_c = run_prerank(rnk, custom_sets,                  out_dir, 'custom') if custom_sets else None

        for df, label in [(df_h, 'hallmark'), (df_g, 'gobp'), (df_c, 'custom')]:
            if df is not None:
                make_bar(df, f'{pop} {method} — {label}',
                         f'{out_dir}/{label}_top20.pdf')


if __name__ == '__main__':
    main()
