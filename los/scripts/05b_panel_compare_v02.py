#!/usr/bin/env python3
"""LOS panel_compare: 6-method long panel.

Methods: bsBSLMM, BSLMM, LASSO, BLUP, TIGAR_EN, TIGAR_DPR.

Inputs (per population POP in {CA, AA}):
  bsBSLMM CV   : results/los_{POP}/bsbslmm_chr{N}.csv (cv_avg_r, cv_mean_r2)
  bsBSLMM test : results/los_{POP}/bsbslmm_test_chr{N}/chr{N}/{GENE}/test_results.json
  BSLMM   CV   : results/los_{POP}/bslmm_cv/chr{N}/{GENE}/cv_results.json
  BSLMM   test : results/los_{POP}/bslmm_test/chr{N}/{GENE}/test_results.json
  LASSO   CV   : results/los_{POP}/lasso_cv/chr{N}/{GENE}/cv_results.json
  LASSO   test : results/los_{POP}/lasso_test/chr{N}/{GENE}/test_results.json
  BLUP    CV   : results/los_{POP}/blup_cv/chr{N}/{GENE}/cv_results.json
  BLUP    test : results/los_{POP}/blup_test/chr{N}/{GENE}/test_results.json
  TIGAR_EN  CV : results/los_{POP}/tigar_elastic_net_chr{N}/array_*/EN_CHR{N}/CHR{N}_EN_train_GeneInfo.txt
                 cols: CHROM GeneStart GeneEnd TargetID GeneName ... CVR2 ...
  TIGAR_DPR CV : results/los_{POP}/tigar_dpr_chr{N}/array_*/DPR_CHR{N}/CHR{N}_DPR_train_GeneInfo.txt
  TIGAR_*   test: NOT YET COMPUTED (would require TIGAR_GReX_Pred.sh × test VCF).
                  Rows are emitted with test_r=NaN / test_eval=False / n_test=0.

Output:
  results/analysis_panel_los_v02/panel_long_all.csv
  results/analysis_panel_los_v02/cross_pop_report.md
  results/analysis_panel_los_v02/los_h2h_v02.md   (paired Wilcoxon bsBSLMM vs each baseline)
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '/path/to/bsBSLMM')
CHRS = list(range(1, 23))
CV_GATE = 0.01
TEST_GATES = [0.1, 0.2, 0.3]
METHODS = ['bsBSLMM', 'BSLMM', 'LASSO', 'BLUP', 'TIGAR_EN', 'TIGAR_DPR']

PANEL_COLS = ['gene_id', 'gene_name', 'chrom', 'method', 'pop',
              'cv_r', 'cv_r2', 'cv_pass', 'test_r', 'test_eval', 'n_test']


# -------------- bsBSLMM --------------
def load_bsbslmm_cv(pop, chrom):
    p = f'{PROJECT_ROOT}/results/los_{pop}/bsbslmm_chr{chrom}.csv'
    if not os.path.exists(p):
        return pd.DataFrame(columns=['gene_id', 'cv_r', 'cv_r2'])
    df = pd.read_csv(p, usecols=['gene_id', 'cv_avg_r', 'cv_mean_r2'])
    return df.rename(columns={'cv_avg_r': 'cv_r', 'cv_mean_r2': 'cv_r2'})


def load_bsbslmm_test(pop, chrom):
    root = f'{PROJECT_ROOT}/results/los_{pop}/bsbslmm_test_chr{chrom}/chr{chrom}'
    rows = []
    for f in glob.glob(os.path.join(root, '*', 'test_results.json')):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if d.get('status') != 'success':
            continue
        gid = d.get('gene_id') or os.path.basename(os.path.dirname(f))
        gname = d.get('gene_name')
        r = d.get('test_pearson_r')
        nt = d.get('n_test', 0)
        if r is not None and not np.isnan(r):
            rows.append((gid, gname, float(r), int(nt or 0)))
    return pd.DataFrame(rows, columns=['gene_id', 'gene_name', 'test_r', 'n_test'])


# -------------- per-gene-JSON pattern (BSLMM/LASSO/BLUP) --------------
def load_pergene_cv(pop, chrom, method_dir):
    root = f'{PROJECT_ROOT}/results/los_{pop}/{method_dir}/chr{chrom}'
    rows = []
    for f in glob.glob(os.path.join(root, '*', 'cv_results.json')):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        gid = d.get('gene_id') or os.path.basename(os.path.dirname(f))
        gname = d.get('gene_name')
        r = d.get('avg_r_cv', np.nan)
        r2 = d.get('avg_r2_cv', np.nan)
        if r is None or np.isnan(r):
            continue
        rows.append((gid, gname, float(r), float(r2)))
    return pd.DataFrame(rows, columns=['gene_id', 'gene_name_cv', 'cv_r', 'cv_r2'])


def load_pergene_test(pop, chrom, method_dir):
    root = f'{PROJECT_ROOT}/results/los_{pop}/{method_dir}/chr{chrom}'
    rows = []
    for f in glob.glob(os.path.join(root, '*', 'test_results.json')):
        try:
            d = json.load(open(f))
        except Exception:
            continue
        if d.get('status') != 'success':
            continue
        gid = d.get('gene_id') or os.path.basename(os.path.dirname(f))
        gname = d.get('gene_name')
        r = d.get('test_pearson_r')
        nt = d.get('n_test', 0)
        if r is None or np.isnan(r):
            continue
        rows.append((gid, gname, float(r), int(nt or 0)))
    return pd.DataFrame(rows, columns=['gene_id', 'gene_name', 'test_r', 'n_test'])


# -------------- TIGAR --------------
def load_tigar_test(pop, chrom, kind):
    """Load TIGAR held-out test r by joining Pred_GReX.txt (from 03_predict.sh)
    against the LOS test expression file. Pearson r per gene over the matched
    test samples; n_test is the number of matched sample columns.
    """
    method_dir = f'tigar_{kind}_chr{chrom}'
    pred_file = (f'{PROJECT_ROOT}/results/los_{pop}/{method_dir}/'
                 f'Pred_CHR{chrom}/CHR{chrom}_Pred_GReX.txt')
    expr_file = (f'/path/to/data/LOS_mRNA/split/LOS_{pop}/'
                 f'LOS_chr{chrom}_{pop}_test_gene_exp_peer_adjusted.txt')
    cols = ['gene_id', 'gene_name', 'test_r', 'n_test']
    if not (os.path.exists(pred_file) and os.path.exists(expr_file)):
        return pd.DataFrame(columns=cols)
    try:
        pred = pd.read_csv(pred_file, sep='\t')
        expr = pd.read_csv(expr_file, sep='\t')
    except Exception as e:
        print(f'  [warn] tigar test load {pop} chr{chrom} {kind}: {e}', flush=True)
        return pd.DataFrame(columns=cols)
    # Expected pred header: CHROM GeneStart GeneEnd TargetID GeneName <samples>
    # Expected expr header: TargetID GeneName Chr GeneStart GeneEnd <samples>
    if 'TargetID' not in pred.columns or 'TargetID' not in expr.columns:
        return pd.DataFrame(columns=cols)
    # Sample columns are everything after the 5 metadata columns
    pred_samples = [c for c in pred.columns if c not in
                    ('CHROM', 'GeneStart', 'GeneEnd', 'TargetID', 'GeneName')]
    expr_samples = [c for c in expr.columns if c not in
                    ('TargetID', 'GeneName', 'Chr', 'GeneStart', 'GeneEnd')]
    shared = [s for s in pred_samples if s in expr_samples]
    if not shared:
        return pd.DataFrame(columns=cols)
    # Merge on TargetID then compute Pearson r per gene
    p = pred.set_index('TargetID')[['GeneName'] + shared]
    e = expr.set_index('TargetID')[shared]
    common_genes = p.index.intersection(e.index)
    rows = []
    for g in common_genes:
        yhat = pd.to_numeric(p.loc[g, shared], errors='coerce').to_numpy()
        y    = pd.to_numeric(e.loc[g, shared], errors='coerce').to_numpy()
        mask = ~(np.isnan(yhat) | np.isnan(y))
        if mask.sum() < 5 or np.nanstd(yhat[mask]) == 0 or np.nanstd(y[mask]) == 0:
            r = float('nan')
        else:
            r = float(np.corrcoef(yhat[mask], y[mask])[0, 1])
        rows.append({
            'gene_id': g, 'gene_name': p.loc[g, 'GeneName'] if isinstance(p.loc[g, 'GeneName'], str) else None,
            'test_r': r, 'n_test': int(mask.sum()),
        })
    return pd.DataFrame(rows, columns=cols)


def load_tigar_cv(pop, chrom, kind):
    """kind in {'elastic_net','dpr'}. Scans all array_*/EN_CHR{N}|DPR_CHR{N}/CHR{N}_*_train_GeneInfo.txt."""
    method_dir = f'tigar_{kind}_chr{chrom}'
    root = f'{PROJECT_ROOT}/results/los_{pop}/{method_dir}'
    sub = 'EN_CHR' if kind == 'elastic_net' else 'DPR_CHR'
    tag = 'EN' if kind == 'elastic_net' else 'DPR'
    pattern = os.path.join(root, 'array_*', f'{sub}{chrom}', f'CHR{chrom}_{tag}_train_GeneInfo.txt')
    files = glob.glob(pattern)
    if not files:
        return pd.DataFrame(columns=['gene_id', 'gene_name_cv', 'cv_r', 'cv_r2'])
    frames = []
    for f in files:
        try:
            df = pd.read_csv(f, sep='\t')
        except Exception as e:
            print(f'  [warn] {f}: {e}', flush=True)
            continue
        if df.empty:
            continue
        # Column 'CVR2' is the 5-fold CV R^2 in TIGAR; sign of r is unknown so set cv_r=sqrt(max(CVR2,0))
        df = df[['TargetID', 'GeneName', 'CVR2']].rename(
            columns={'TargetID': 'gene_id', 'GeneName': 'gene_name_cv', 'CVR2': 'cv_r2'})
        df['cv_r2'] = pd.to_numeric(df['cv_r2'], errors='coerce')
        df['cv_r'] = np.sqrt(df['cv_r2'].clip(lower=0))
        frames.append(df[['gene_id', 'gene_name_cv', 'cv_r', 'cv_r2']])
    if not frames:
        return pd.DataFrame(columns=['gene_id', 'gene_name_cv', 'cv_r', 'cv_r2'])
    out = pd.concat(frames, ignore_index=True)
    out = out.drop_duplicates(subset=['gene_id'], keep='first')
    return out


# -------------- per-method assemblers --------------
def build_method(pop, chrom, method):
    if method == 'bsBSLMM':
        cv = load_bsbslmm_cv(pop, chrom)
        te = load_bsbslmm_test(pop, chrom)
    elif method == 'BSLMM':
        cv = load_pergene_cv(pop, chrom, 'bslmm_cv')
        te = load_pergene_test(pop, chrom, 'bslmm_test')
    elif method == 'LASSO':
        cv = load_pergene_cv(pop, chrom, 'lasso_cv')
        te = load_pergene_test(pop, chrom, 'lasso_test')
    elif method == 'BLUP':
        cv = load_pergene_cv(pop, chrom, 'blup_cv')
        te = load_pergene_test(pop, chrom, 'blup_test')
    elif method == 'TIGAR_EN':
        cv = load_tigar_cv(pop, chrom, 'elastic_net')
        te = load_tigar_test(pop, chrom, 'elastic_net')
    elif method == 'TIGAR_DPR':
        cv = load_tigar_cv(pop, chrom, 'dpr')
        te = load_tigar_test(pop, chrom, 'dpr')
    else:
        raise ValueError(method)
    if 'gene_name_cv' not in cv.columns:
        cv['gene_name_cv'] = None
    merged = cv.merge(te, on='gene_id', how='left')
    merged['method'] = method
    merged['chrom'] = chrom
    merged['pop'] = pop
    # prefer test-side gene_name (richer), else CV-side
    merged['gene_name'] = merged['gene_name'].fillna(merged['gene_name_cv'])
    merged = merged.drop(columns=['gene_name_cv'])
    return merged


def build_pop_long(pop):
    frames = []
    for chrom in CHRS:
        for method in METHODS:
            df = build_method(pop, chrom, method)
            frames.append(df)
            print(f'  {pop} chr{chrom} {method}: rows={len(df)} test_eval={df["test_r"].notna().sum()}', flush=True)
    out = pd.concat(frames, ignore_index=True)
    out['cv_pass'] = out['cv_r2'].fillna(-np.inf) >= CV_GATE
    out['test_eval'] = out['test_r'].notna()
    out['n_test'] = out['n_test'].fillna(0).astype(int)
    out = out[PANEL_COLS]
    return out


# -------------- reporting --------------
def df_to_md(df):
    cols = list(df.reset_index().columns)
    sep = '|' + '|'.join(['---'] * len(cols)) + '|'
    head = '|' + '|'.join(str(c) for c in cols) + '|'
    body = []
    for _, row in df.reset_index().iterrows():
        body.append('|' + '|'.join(
            f'{v:.4g}' if isinstance(v, (float, np.floating)) else str(v) for v in row) + '|')
    return '\n'.join([head, sep] + body)


def yield_table(long_df, pop):
    sub = long_df[long_df['pop'] == pop]
    rows = []
    for m in METHODS:
        s = sub[sub['method'] == m]
        cvp = int(s['cv_pass'].sum())
        s_eval = s[s['cv_pass'] & s['test_eval']]
        row = {'method': m,
               'n_total': int(len(s)),
               'cv_pass_n': cvp,
               'test_eval_n': int(len(s_eval)),
               'mean_test_r_cvpass': float(s_eval['test_r'].mean()) if len(s_eval) else np.nan}
        for g in TEST_GATES:
            row[f'cv∩test>{g}'] = int((s_eval['test_r'] > g).sum())
        rows.append(row)
    return pd.DataFrame(rows).set_index('method')


def h2h_pair(long_df, pop, A, B, gate='dual'):
    """gate='cv': require both A and B cv_pass.
       gate='dual': require both A and B cv_pass AND test_eval (paired)."""
    sub = long_df[long_df['pop'] == pop]
    a = sub[sub['method'] == A]
    b = sub[sub['method'] == B]
    if gate == 'cv':
        a = a[a['cv_pass']]
        b = b[b['cv_pass']]
        # need test_r anyway for delta
        a = a[a['test_eval']]
        b = b[b['test_eval']]
    else:  # dual = require both gates same way; equivalent for paired set
        a = a[a['cv_pass'] & a['test_eval']]
        b = b[b['cv_pass'] & b['test_eval']]
    mer = a[['gene_id', 'test_r']].merge(b[['gene_id', 'test_r']],
                                          on='gene_id', suffixes=(f'_{A}', f'_{B}'))
    n = len(mer)
    if n < 5:
        return {'pair': f'{A}-vs-{B}', 'gate': gate, 'n_shared': n}
    d = mer[f'test_r_{A}'] - mer[f'test_r_{B}']
    if (d != 0).any():
        try:
            stat, p = wilcoxon(d)
        except Exception:
            stat, p = np.nan, np.nan
    else:
        stat, p = np.nan, np.nan
    return {
        'pair': f'{A}-vs-{B}',
        'gate': gate,
        'n_shared': n,
        f'mean_{A}': float(mer[f'test_r_{A}'].mean()),
        f'mean_{B}': float(mer[f'test_r_{B}'].mean()),
        'mean_delta': float(d.mean()),
        f'{A}_wins_pct': float((d > 0).mean() * 100),
        'wilcoxon_p': float(p) if p is not None and not np.isnan(p) else None,
    }


def write_h2h(long_df, out_md):
    lines = ['# LOS — paired Wilcoxon H2H (bsBSLMM vs each baseline)', '']
    for pop in ('CA', 'AA'):
        lines.append(f'## pop = {pop}')
        lines.append('')
        for B in [m for m in METHODS if m != 'bsBSLMM']:
            for gate in ('cv', 'dual'):
                h = h2h_pair(long_df, pop, 'bsBSLMM', B, gate=gate)
                lines.append(f'### {h["pair"]} — gate={gate}')
                for k, v in h.items():
                    if k in ('pair', 'gate'):
                        continue
                    lines.append(f'- **{k}**: {v}')
                lines.append('')
    with open(out_md, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def write_cross(long_df, out_md):
    lines = ['# LOS panel_compare — cross-population yield', '']
    for pop in ('CA', 'AA'):
        lines.append(f'## pop = {pop}')
        lines.append('')
        lines.append('### Yield (cv_r² ≥ 0.01)')
        lines.append('')
        lines.append(df_to_md(yield_table(long_df, pop)))
        lines.append('')
    with open(out_md, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pops', default='CA,AA')
    ap.add_argument('--out-dir', default=f'{PROJECT_ROOT}/results/analysis_panel_los_v02')
    args = ap.parse_args()

    pops = [p.strip() for p in args.pops.split(',') if p.strip()]
    os.makedirs(args.out_dir, exist_ok=True)

    all_frames = []
    for pop in pops:
        print(f'=== Building long panel for pop={pop} ===', flush=True)
        long = build_pop_long(pop)
        all_frames.append(long)
        print(f'  pop={pop}: total rows={len(long)} (sum of 6 methods over 22 chrs)', flush=True)

    combined = pd.concat(all_frames, ignore_index=True)
    csv_path = os.path.join(args.out_dir, 'panel_long_all.csv')
    combined.to_csv(csv_path, index=False)
    print(f'  -> {csv_path} ({len(combined)} rows)', flush=True)

    write_cross(combined, os.path.join(args.out_dir, 'cross_pop_report.md'))
    write_h2h(combined, os.path.join(args.out_dir, 'los_h2h_v02.md'))
    print(f'  -> {args.out_dir}/cross_pop_report.md', flush=True)
    print(f'  -> {args.out_dir}/los_h2h_v02.md', flush=True)


if __name__ == '__main__':
    main()
