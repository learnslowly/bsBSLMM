#!/usr/bin/env python3
"""Ablation: BSLMM vs bsBSLMM (block-only) vs bsBSLMM (full bsBSLMM: block + TSS prior)
across all 22 autosomes. Decomposes the contribution of each architectural
addition relative to vanilla BSLMM.

For each chr × method, pulls per-gene CV r̄ and test r from the cached
results dirs:
    BSLMM   : results/benchmark_G/bslmm_cv/chr{c}/<gene>/cv_results.json
              results/benchmark_G/bslmm_test/chr{c}/<gene>/test_results.json
    bsBSLMM (block-only): multiple cache locations depending on chromosome
              (bsbslmm_block_only_fulldev_chr{c}/chr{c}/...)
    bsBSLMM (full): results/benchmark_G/bsbslmm_fulldev_chr{c}/chr{c}/...
              + bsbslmm_cv_chr{c}_chunk*.csv

Output: ablation_report.md with yield, mean test_r, H2H Wilcoxon, and
the per-feature contribution decomposition.
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bsbslmm.paths import (
    tigar_geneinfo, tigar_pred_grex, geuvadis_expr_test,
)

CHRS_DEFAULT = list(range(1, 23))   # all autosomes 1..22
CV_THRESHOLD = 0.01                  # matches panel_compare.py + TIGAR paper convention


def df_to_md(df, floatfmt='.4f'):
    """Plain-text markdown table without depending on `tabulate`."""
    cols = list(df.columns)
    lines = []
    lines.append('| ' + ' | '.join(str(c) for c in cols) + ' |')
    lines.append('|' + '|'.join(['---'] * len(cols)) + '|')
    for _, row in df.iterrows():
        cells = []
        for c in cols:
            v = row[c]
            if isinstance(v, float):
                cells.append(format(v, floatfmt) if not np.isnan(v) else '–')
            elif isinstance(v, (int, np.integer)):
                cells.append(str(int(v)))
            else:
                cells.append(str(v))
        lines.append('| ' + ' | '.join(cells) + ' |')
    return '\n'.join(lines)


def _load_test_dir(test_dir):
    """Walk a test_results.json tree and return {gene: r}."""
    out = {}
    for f in glob.glob(os.path.join(test_dir, '*', 'test_results.json')):
        try:
            d = json.load(open(f))
            if d.get('status') == 'success':
                gid = d.get('gene_id') or os.path.basename(os.path.dirname(f))
                r = d.get('test_pearson_r', d.get('pearson_r', d.get('r')))
                if r is not None and not np.isnan(r):
                    out[gid] = float(r)
        except Exception:
            pass
    return out


def _load_cv_dir_jsons(cv_dir):
    """Walk a cv_results.json tree and return {gene: avg_r_cv}."""
    out = {}
    for f in glob.glob(os.path.join(cv_dir, '*', 'cv_results.json')):
        try:
            d = json.load(open(f))
            gid = d.get('gene_id') or os.path.basename(os.path.dirname(f))
            r = d.get('avg_r_cv')
            if r is not None and not np.isnan(r):
                out[gid] = float(r)
        except Exception:
            pass
    return out


def _load_cv_csvs(pattern, key='gene_id', val='cv_avg_r'):
    """Concatenate per-task chunk CSVs and return {gene: cv_avg_r}."""
    out = {}
    for f in glob.glob(pattern):
        try:
            df = pd.read_csv(f)
            if key in df.columns and val in df.columns:
                out.update(dict(zip(df[key], df[val])))
        except Exception:
            pass
    return out


def load_bslmm(chrom):
    cv = _load_cv_dir_jsons(f'results/benchmark_G/bslmm_cv/chr{chrom}')
    te = _load_test_dir(f'results/benchmark_G/bslmm_test/chr{chrom}')
    return cv, te


def _gene_set_for_chr(chrom):
    """Return the set of Ensembl gene IDs for a chromosome from the
    canonical gene list. Used to filter CV CSVs whose contents may
    span multiple chromosomes due to legacy naming."""
    p = f'data/real_G/gene_list_chr{chrom}.txt'
    if not os.path.exists(p):
        return None
    with open(p) as f:
        return set(line.strip() for line in f if line.strip())


def load_block_only(chrom):
    """bsBSLMM block-only (constant π_s, no TSS prior) — cache layout differs by chr.

    chr20 cache predates the per-chr naming convention; its CV CSVs are named without a chr
    suffix (`_long_chunk*.csv`). chr1/5/6/19 follow the
    `_long_chr{N}_chunk*.csv` convention.
    """
    if chrom == 20:
        cv_patterns = ['results/benchmark_G/bsbslmm_block_only_cv_chr20_chunk*.csv']
    else:
        cv_patterns = [
            f'results/benchmark_G/bsbslmm_block_only_cv_chr{chrom}_chunk*.csv',
            f'results/benchmark_G/bsbslmm_block_only_cv_chr{chrom}_oomfix_chunk*.csv',
        ]
    test_candidates = [
        f'results/benchmark_G/bsbslmm_block_only_test_chr{chrom}/chr{chrom}',
        f'results/benchmark_G/bsbslmm_block_only_test_chr{chrom}_oomfix/chr{chrom}',
    ]
    chr_genes = _gene_set_for_chr(chrom)
    cv = {}
    for pat in cv_patterns:
        cv.update(_load_cv_csvs(pat))
    if chr_genes is not None:
        cv = {g: r for g, r in cv.items() if g in chr_genes}
    te = {}
    for d in test_candidates:
        if os.path.isdir(d):
            te.update(_load_test_dir(d))
    if chr_genes is not None:
        te = {g: r for g, r in te.items() if g in chr_genes}
    return cv, te


def load_bsbslmm(chrom):
    """bsBSLMM (block + TSS-distance-aware π_s)."""
    cv_csv_pattern = f'results/benchmark_G/bsbslmm_cv_chr{chrom}_chunk*.csv'
    test_dir = f'results/benchmark_G/bsbslmm_test_chr{chrom}/chr{chrom}'
    cv = _load_cv_csvs(cv_csv_pattern)
    te = _load_test_dir(test_dir) if os.path.isdir(test_dir) else {}
    return cv, te


def load_tigar(chrom, which='EN'):
    """TIGAR EN or DPR. Returns (cv_dict, test_dict) keyed by gene_id.

    Paths resolve through bsbslmm.paths (anchored on $TIGAR_ROOT and
    $DATA_DIR per README §1).

    cv_r is taken from CVR2 column of CHR{N}_{EN|DPR}_GeneInfo.txt
    (TIGAR reports cv_r²; we square-root and use as cv_r for the
    `cv_r²≥CV_THRESHOLD` yield filter to be apples-to-apples).
    test_r is computed from Pred_GReX vs the held-out expression file.
    """
    info = tigar_geneinfo(which, chrom)
    if not info.exists():
        return {}, {}
    df = pd.read_csv(info, sep='\t')
    if 'CVR2' in df.columns:
        cv = dict(zip(df['TargetID'], np.sqrt(df['CVR2'].clip(lower=0))))
    else:
        cv = {}
    pred = tigar_pred_grex(which, chrom)
    expr = geuvadis_expr_test(chrom)
    test = {}
    if pred.exists() and expr.exists():
        try:
            p = pd.read_csv(pred, sep='\t')
            o = pd.read_csv(expr, sep='\t')
            sample_cols_p = [c for c in p.columns
                             if c not in {'CHROM','GeneStart','GeneEnd',
                                          'TargetID','GeneName'}]
            sample_cols_o = [c for c in o.columns
                             if c not in {'CHROM','GeneStart','GeneEnd',
                                          'TargetID','GeneName'}]
            shared = [s for s in sample_cols_p if s in sample_cols_o]
            for _, row in p.iterrows():
                gid = row['TargetID']
                obs_row = o[o['TargetID'] == gid]
                if len(obs_row) == 0 or len(shared) < 5:
                    continue
                pv = pd.to_numeric(row[shared], errors='coerce').values
                ov = pd.to_numeric(obs_row[shared].iloc[0], errors='coerce').values
                m = np.isfinite(pv) & np.isfinite(ov)
                if m.sum() < 5 or np.std(pv[m]) < 1e-10:
                    continue
                test[gid] = float(np.corrcoef(pv[m], ov[m])[0, 1])
        except Exception:
            pass
    return cv, test


def yield_count(d, threshold=CV_THRESHOLD):
    """Genes with cv_r²>=threshold (cv_r>=√threshold)."""
    sqrt_t = np.sqrt(threshold)
    return sum(1 for r in d.values() if not np.isnan(r) and r >= sqrt_t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--chrs', default=','.join(str(c) for c in CHRS_DEFAULT))
    ap.add_argument('--output_dir', default='results/benchmark_G/analysis_ablation')
    ap.add_argument('--test_r_threshold', type=float, default=None,
                    help='Optional held-out test_r gate for "well-predicted" '
                         'yield (manuscript dual gate; default None = CV-only).')
    args = ap.parse_args()
    chrs = [int(c) for c in args.chrs.split(',')]
    if args.test_r_threshold is not None and \
       args.output_dir == 'results/benchmark_G/analysis_ablation':
        args.output_dir = (f'results/benchmark_G/analysis_ablation_t'
                           f'{int(args.test_r_threshold*100):02d}')
    os.makedirs(args.output_dir, exist_ok=True)
    TR_T = args.test_r_threshold

    def passes(cv, te):
        """Apply CV gate, plus dual-gate test_r gate if configured."""
        cv_pass = (cv ** 2) >= CV_THRESHOLD
        if TR_T is None:
            return cv_pass
        return cv_pass & te.notna() & (te > TR_T)

    rows = []
    for c in chrs:
        bslmm_cv, bslmm_test = load_bslmm(c)
        bo_cv, bo_test = load_block_only(c)
        bs_cv, bs_test = load_bsbslmm(c)
        ten_cv, ten_test = load_tigar(c, which='EN')
        tdpr_cv, tdpr_test = load_tigar(c, which='DPR')
        union = (set(bslmm_cv) | set(bo_cv) | set(bs_cv)
                 | set(ten_cv) | set(tdpr_cv))
        for gid in union:
            rows.append(dict(
                chrom=c, gene_id=gid,
                bslmm_cv_r=bslmm_cv.get(gid, np.nan),
                bsbslmm_block_only_cv_r=bo_cv.get(gid, np.nan),
                bsbslmm_cv_r=bs_cv.get(gid, np.nan),
                tigar_en_cv_r=ten_cv.get(gid, np.nan),
                tigar_dpr_cv_r=tdpr_cv.get(gid, np.nan),
                bslmm_test_r=bslmm_test.get(gid, np.nan),
                bsbslmm_block_only_test_r=bo_test.get(gid, np.nan),
                bsbslmm_test_r=bs_test.get(gid, np.nan),
                tigar_en_test_r=ten_test.get(gid, np.nan),
                tigar_dpr_test_r=tdpr_test.get(gid, np.nan),
            ))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.output_dir, 'ablation_long.csv'), index=False)

    # Methods to summarise: BSLMM, bsBSLMM (block-only), bsBSLMM are the
    # ablation chain; TIGAR EN/DPR are baselines included for manuscript
    # completeness.
    METHODS = [
        ('BSLMM',                   'bslmm_cv_r',     'bslmm_test_r'),
        ('bsBSLMM (block-only)',    'bsbslmm_block_only_cv_r',       'bsbslmm_block_only_test_r'),
        ('bsBSLMM',                 'bsbslmm_cv_r',       'bsbslmm_test_r'),
        ('TIGAR EN',                'tigar_en_cv_r',  'tigar_en_test_r'),
        ('TIGAR DPR',               'tigar_dpr_cv_r', 'tigar_dpr_test_r'),
    ]

    # Yield per chr per method (CV gate, plus optional test_r dual gate)
    yield_rows = []
    for c in chrs:
        sub = df[df.chrom == c]
        row = {'chrom': c}
        for name, cv_col, te_col in METHODS:
            row[name] = int(passes(sub[cv_col], sub[te_col]).sum())
        yield_rows.append(row)
    yield_df = pd.DataFrame(yield_rows)
    yield_df.loc['TOTAL'] = (['TOTAL']
                             + [int(yield_df[name].sum()) for name, _, _ in METHODS])

    # Mean test_r among gate-passing genes
    mean_rows = []
    for c in chrs:
        sub = df[df.chrom == c]
        row = {'chrom': c}
        for name, cv_col, te_col in METHODS:
            sel = passes(sub[cv_col], sub[te_col])
            row[name] = float(sub.loc[sel, te_col].mean()) if sel.any() else float('nan')
        mean_rows.append(row)
    mean_df = pd.DataFrame(mean_rows)
    overall_row = {'chrom': 'OVERALL'}
    for name, cv_col, te_col in METHODS:
        sel = passes(df[cv_col], df[te_col])
        overall_row[name] = round(float(df.loc[sel, te_col].mean()), 4) if sel.any() else float('nan')
    mean_df.loc['OVERALL'] = [overall_row[c] for c in mean_df.columns]

    # H2H — stratified by signal strength.
    # "Strong-signal both pass": cv_r² ≥ CV_THRESHOLD in BOTH methods →
    # apples-to-apples comparison on genes both methods can fit.
    # "Yield-only" (gain): cv_r² ≥ CV_THRESHOLD in NEW only → method finds
    # genes the older method missed; no H2H possible.
    h2h_rows = []
    for c in chrs:
        sub = df[df.chrom == c]
        # The new_col / old_col strings are spliced into f'{name}_cv_r' and
        # f'{name}_test_r' to look up columns in `df` — they MUST exactly match
        # the lowercase column names emitted at L228-234 (bsbslmm_block_only_*,
        # bsbslmm_*, bslmm_*). The display label is the first element.
        for label, new_col, old_col in [
            ('bsBSLMM-block-only_vs_BSLMM', 'bsbslmm_block_only', 'bslmm'),
            ('bsBSLMM_vs_bsBSLMM-block-only', 'bsbslmm', 'bsbslmm_block_only'),
            ('bsBSLMM_vs_BSLMM',             'bsbslmm', 'bslmm'),
        ]:
            cv_new = f'{new_col}_cv_r'; cv_old = f'{old_col}_cv_r'
            t_new  = f'{new_col}_test_r'; t_old = f'{old_col}_test_r'
            new_pass = passes(sub[cv_new], sub[t_new])
            old_pass = passes(sub[cv_old], sub[t_old])
            both_pass = new_pass & old_pass
            new_only  = new_pass & ~old_pass
            old_only  = ~new_pass & old_pass

            # H2H on apples-to-apples
            sh = sub[both_pass].dropna(subset=[t_new, t_old])
            if len(sh) >= 10:
                a = sh[t_new].values; b = sh[t_old].values
                try:
                    _, pval = wilcoxon(a, b)
                except Exception:
                    pval = float('nan')
                row = dict(chrom=c, comparison=label,
                           stratum='both_pass',
                           n=len(sh),
                           wins_new=int((a > b).sum()),
                           mean_delta=float(np.mean(a - b)),
                           wilcoxon_p=pval)
                h2h_rows.append(row)

            # Yield-only contributions (new picks up, old misses)
            yo = sub[new_only].dropna(subset=[t_new])
            if len(yo) > 0:
                h2h_rows.append(dict(
                    chrom=c, comparison=label,
                    stratum='new_only_yield',
                    n=int(len(yo)),
                    wins_new=int(len(yo)),
                    mean_delta=float(yo[t_new].mean()),
                    wilcoxon_p=float('nan'),
                ))

            # Yield "loss" (old passes, new misses)
            ol = sub[old_only].dropna(subset=[t_old])
            if len(ol) > 0:
                h2h_rows.append(dict(
                    chrom=c, comparison=label,
                    stratum='old_only_yield',
                    n=int(len(ol)),
                    wins_new=0,
                    mean_delta=-float(ol[t_old].mean()),
                    wilcoxon_p=float('nan'),
                ))

    h2h_df = pd.DataFrame(h2h_rows)

    # Build report
    report = []
    report.append('# Ablation — BSLMM → bsBSLMM (block-only) → bsBSLMM (+ TSS prior)\n')
    chr_list = ', '.join(str(c) for c in chrs)
    report.append(f'Three-way comparison on chr{{ {chr_list} }}, matched-MCMC schedule.\n')
    gate_str = f'cv_r²≥{CV_THRESHOLD}'
    if TR_T is not None:
        gate_str += f' AND test_r>{TR_T}'
    report.append(f'## Yield (genes with {gate_str})\n')
    report.append(df_to_md(yield_df, floatfmt='.0f'))
    report.append('\n## Mean test_r among CV-passing genes\n')
    report.append(df_to_md(mean_df))
    report.append('\n## Head-to-head, stratified by signal strength\n')
    report.append('Strata:')
    report.append(f'- `both_pass`     : both methods pass CV (cv_r²≥{CV_THRESHOLD}) — apples-to-apples H2H on genes already fittable')
    report.append('- `new_only_yield`: only the *new* method passes — pure yield gain (no H2H possible)')
    report.append('- `old_only_yield`: only the *old* method passes — yield loss (mean_delta = −r̄_old to make sign comparable)')
    report.append('')
    if len(h2h_df) > 0:
        report.append(df_to_md(h2h_df))
    else:
        report.append('(no comparisons)')

    # Cross-chr aggregated stratified H2H
    if len(h2h_df) > 0:
        agg = (h2h_df.groupby(['comparison', 'stratum'])
                       .agg(n=('n', 'sum'),
                            wins_new=('wins_new', 'sum'),
                            mean_delta=('mean_delta', 'mean'))
                       .reset_index())
        report.append('\n### Aggregated across chromosomes\n')
        report.append(df_to_md(agg))

    report.append('\n## What does each feature contribute?\n')
    report.append('Look at the `both_pass` row for each comparison to read the **prediction-quality**')
    report.append('improvement on genes already fittable. Look at the `new_only_yield` row for the **weak-signal**')
    report.append('contribution (genes the older method misses).')
    report.append('')
    report.append('- **Block spike-and-slab** (BSLMM → bsBSLMM block-only): see *bsBSLMM-block-only_vs_BSLMM* rows.')
    report.append('- **TSS-aware π_s**       (bsBSLMM block-only → bsBSLMM): see *bsBSLMM_vs_bsBSLMM-block-only* rows.')
    report.append('- **Both combined**       (BSLMM → bsBSLMM): see *bsBSLMM_vs_BSLMM* rows.')

    out_path = os.path.join(args.output_dir, 'ablation_report.md')
    with open(out_path, 'w') as f:
        f.write('\n'.join(report))
    print('\n'.join(report))
    print(f'\nWrote {out_path}', flush=True)
    print(f'Wrote {os.path.join(args.output_dir, "ablation_long.csv")}: {len(df)} rows', flush=True)


if __name__ == '__main__':
    main()
