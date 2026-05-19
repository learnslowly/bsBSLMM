#!/usr/bin/env python3
"""LOS enrichment analysis.

For each cohort (CA, AA, ALL) and each target gene set:
  5a — Asymmetric one-sided Fisher: each query Q ∈ {G_new^bsBSLMM, G_new^BSLMM,
       G_shared} vs background G_eligible.  OR (95% CI), p, BH-q.
  5b — Symmetric direct Fisher (HEADLINE):  G_new^bsBSLMM vs G_new^BSLMM with
       BMD-set membership as outcome. Controls for the "bigger yield → more
       overlap" confound by holding the comparison gene-set-size-symmetric.

Inputs:
  --panel_long PATH  long-form CSV with columns
                     `cohort, method, chrom, gene_id, cv_r, test_r`
                     (output of 05_panel_compare.py).
  --target_set NAME=PATH  (repeatable) e.g. --target_set G_Morris-BMD=path/to.txt
  --cohort {CA,AA,ALL}    which cohort to run on (default: CA)
  --cv_r2_threshold FLOAT (default 0.01, matching TIGAR/Nagpal 2019)
  --test_r_threshold FLOAT
                          (default None; pass 0.4 for AA dual-gate matching
                           the bsBSLMM manuscript convention for small test n)
  --output_dir PATH

Outputs:
  enrichment_5a_asymmetric.tsv  (Q, target, n_Q, n_T, overlap, OR, CI_lo, CI_hi, p, q)
  enrichment_5b_symmetric.tsv   (target, a1, b1, a2, b2, OR, CI_lo, CI_hi, p, q)
  yield_summary.tsv             (counts of G_eligible, G_well^*, G_new^*, G_shared, G_improved)
  README.md                     run parameters + interpretation guide
"""
import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


# --------------------------------------------------------------------------
# I/O helpers
# --------------------------------------------------------------------------

def read_gene_set(path):
    """Read a gene-symbol-per-line file, ignoring blanks/comments."""
    genes = set()
    with open(path) as f:
        for ln in f:
            ln = ln.strip()
            if not ln or ln.startswith('#'):
                continue
            # Take only first token if line has multiple
            genes.add(ln.split()[0])
    return genes


def parse_target_set_arg(s):
    """Parse "NAME=PATH" into (name, path)."""
    if '=' not in s:
        raise argparse.ArgumentTypeError(
            f'--target_set expects NAME=PATH, got "{s}"')
    name, path = s.split('=', 1)
    return name, path


# --------------------------------------------------------------------------
# Gene-set construction
# --------------------------------------------------------------------------

def build_well_predicted(panel, cv_r2_threshold, test_r_threshold=None):
    """Return dict: method -> set of gene symbols passing the gate.

    panel is a DataFrame with cv_r and test_r per (gene_id, method).
    """
    # gate1: cv_r² ≥ threshold
    gate1 = (panel['cv_r'] ** 2) >= cv_r2_threshold
    if test_r_threshold is not None:
        gate2 = panel['test_r'].notna() & (panel['test_r'] > test_r_threshold)
        gate = gate1 & gate2
    else:
        gate = gate1
    well_panel = panel[gate]
    return {
        m: set(well_panel.loc[well_panel.method == m, 'gene_id'])
        for m in well_panel.method.unique()
    }


# --------------------------------------------------------------------------
# Fisher tests
# --------------------------------------------------------------------------

def fisher_one_sided_2x2(a, b, c, d):
    """One-sided Fisher (greater) on a 2x2 table.

    Table:
            in_T   not_in_T
    in_Q    a      b
    not_Q   c      d

    Returns (OR, CI_lo, CI_hi, p_one_sided_greater) using Haldane-Anscombe
    correction (+0.5 to all cells) for OR/CI when any cell is zero.
    """
    table = [[a, b], [c, d]]
    res = stats.fisher_exact(table, alternative='greater')
    # OR + log-CI (Haldane-Anscombe)
    a_, b_, c_, d_ = a + 0.5, b + 0.5, c + 0.5, d + 0.5
    or_hat = (a_ * d_) / (b_ * c_)
    se_log = np.sqrt(1/a_ + 1/b_ + 1/c_ + 1/d_)
    ci_lo = np.exp(np.log(or_hat) - 1.96 * se_log)
    ci_hi = np.exp(np.log(or_hat) + 1.96 * se_log)
    return or_hat, ci_lo, ci_hi, res.pvalue


def asymmetric_fisher(query, target, background):
    """Asymmetric Fisher: is query enriched for target genes vs background?"""
    Q = query & background
    T = target & background
    a = len(Q & T)
    b = len(Q - T)
    c = len(T - Q)
    d = len((background - Q) - T)
    return fisher_one_sided_2x2(a, b, c, d)


def symmetric_fisher(group1, group2, target):
    """Symmetric direct Fisher: is group1 more enriched for target than group2?

    Used as the headline test for plan v3 §5b.  Background here is
    group1 ∪ group2 (we're comparing the two yield-additions head-to-head).
    """
    a1 = len(group1 & target)
    b1 = len(group1 - target)
    a2 = len(group2 & target)
    b2 = len(group2 - target)
    return fisher_one_sided_2x2(a1, b1, a2, b2)


# --------------------------------------------------------------------------
# Multiple testing
# --------------------------------------------------------------------------

def bh_fdr(pvals):
    """Benjamini-Hochberg q-values for a list/array of p-values."""
    p = np.asarray(pvals, dtype=float)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    rank = np.arange(1, n + 1)
    q = p[order] * n / rank
    # enforce monotone
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.clip(q, 0, 1)
    return out


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--panel_long', required=True,
                    help='long-form CSV: cohort,method,chrom,gene_id,cv_r,test_r')
    ap.add_argument('--target_set', action='append', required=True,
                    type=parse_target_set_arg,
                    help='NAME=PATH (repeatable). Example: '
                         '--target_set G_Morris-BMD=data/enrichment/.../G_Morris-BMD.txt')
    ap.add_argument('--cohort', default='CA', choices=['CA', 'AA', 'ALL'])
    ap.add_argument('--cv_r2_threshold', type=float, default=0.01)
    ap.add_argument('--test_r_threshold', type=float, default=None,
                    help='If set, dual gate (cv_r²≥X AND test_r>Y).')
    ap.add_argument('--method_proposed', default='bsBSLMM',
                    help='Name of the proposed model in the panel.method column')
    ap.add_argument('--method_baseline', default='BSLMM',
                    help='Name of the baseline model')
    ap.add_argument('--output_dir', required=True)
    args = ap.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1) load panel
    panel = pd.read_csv(args.panel_long)
    if 'cohort' in panel.columns:
        panel = panel[panel['cohort'] == args.cohort]
    n_methods = panel.method.nunique()
    print(f'[panel] {len(panel)} rows, {n_methods} methods, '
          f'{panel.gene_id.nunique()} unique genes (cohort={args.cohort})')

    # 2) build well-predicted sets per method (the gate)
    well = build_well_predicted(panel, args.cv_r2_threshold, args.test_r_threshold)
    if args.method_proposed not in well or args.method_baseline not in well:
        print(f'ERROR: missing methods. Have {sorted(well.keys())}, need '
              f'{args.method_proposed!r} + {args.method_baseline!r}', file=sys.stderr)
        sys.exit(1)
    G_well_p = well[args.method_proposed]
    G_well_b = well[args.method_baseline]
    G_eligible = set(panel.gene_id.unique())
    G_shared = G_well_p & G_well_b
    G_new_p = G_well_p - G_well_b
    G_new_b = G_well_b - G_well_p
    G_improved = set()
    # G_improved: shared genes where ΔR² > 0 (proposed > baseline)
    proposed = panel[panel.method == args.method_proposed].set_index('gene_id')['cv_r']
    baseline = panel[panel.method == args.method_baseline].set_index('gene_id')['cv_r']
    for g in G_shared:
        if g in proposed.index and g in baseline.index:
            if (proposed[g] ** 2) > (baseline[g] ** 2):
                G_improved.add(g)

    print(f'[gates] cv_r²≥{args.cv_r2_threshold}'
          + (f', test_r>{args.test_r_threshold}' if args.test_r_threshold is not None else ''))
    print(f'[yield] eligible={len(G_eligible)} '
          f'well_{args.method_proposed}={len(G_well_p)} '
          f'well_{args.method_baseline}={len(G_well_b)} '
          f'shared={len(G_shared)} '
          f'new_{args.method_proposed}={len(G_new_p)} '
          f'new_{args.method_baseline}={len(G_new_b)} '
          f'improved={len(G_improved)}')

    # 3) load target sets
    targets = {}
    for name, path in args.target_set:
        targets[name] = read_gene_set(path)
        print(f'[target] {name}: {len(targets[name])} genes (from {path})')

    # 4) Analysis 5a: asymmetric Fisher per query × target
    rows_5a = []
    for q_name, Q in [(f'G_new_{args.method_proposed}', G_new_p),
                      (f'G_new_{args.method_baseline}', G_new_b),
                      ('G_shared', G_shared)]:
        for t_name, T in targets.items():
            or_, lo, hi, p = asymmetric_fisher(Q, T, G_eligible)
            rows_5a.append({
                'query': q_name, 'target': t_name,
                'n_query_in_bkg': len(Q & G_eligible),
                'n_target_in_bkg': len(T & G_eligible),
                'overlap': len(Q & T & G_eligible),
                'odds_ratio': or_, 'CI_lo': lo, 'CI_hi': hi, 'p': p,
            })
    df_5a = pd.DataFrame(rows_5a)
    df_5a['q_BH'] = bh_fdr(df_5a['p'].values)
    df_5a.to_csv(out / 'enrichment_5a_asymmetric.tsv', sep='\t', index=False)
    print(f'[5a] wrote {out / "enrichment_5a_asymmetric.tsv"} ({len(df_5a)} tests)')

    # 5) Analysis 5b: symmetric headline test
    rows_5b = []
    for t_name, T in targets.items():
        or_, lo, hi, p = symmetric_fisher(G_new_p, G_new_b, T)
        rows_5b.append({
            'target': t_name,
            f'a1_{args.method_proposed}_in_T': len(G_new_p & T),
            f'b1_{args.method_proposed}_not_T': len(G_new_p - T),
            f'a2_{args.method_baseline}_in_T': len(G_new_b & T),
            f'b2_{args.method_baseline}_not_T': len(G_new_b - T),
            'odds_ratio': or_, 'CI_lo': lo, 'CI_hi': hi, 'p': p,
        })
    df_5b = pd.DataFrame(rows_5b)
    df_5b['q_BH'] = bh_fdr(df_5b['p'].values)
    df_5b.to_csv(out / 'enrichment_5b_symmetric.tsv', sep='\t', index=False)
    print(f'[5b] wrote {out / "enrichment_5b_symmetric.tsv"} ({len(df_5b)} tests)')

    # 6) yield summary
    yld = pd.DataFrame([
        ('G_eligible', len(G_eligible)),
        (f'G_well^{args.method_proposed}', len(G_well_p)),
        (f'G_well^{args.method_baseline}', len(G_well_b)),
        ('G_shared', len(G_shared)),
        (f'G_new^{args.method_proposed}', len(G_new_p)),
        (f'G_new^{args.method_baseline}', len(G_new_b)),
        ('G_improved', len(G_improved)),
    ], columns=['set', 'count'])
    yld.to_csv(out / 'yield_summary.tsv', sep='\t', index=False)
    print(f'[yield] wrote {out / "yield_summary.tsv"}')

    # 7) joint BH-q across 5a + 5b combined (per plan v3 §5c)
    all_p = pd.concat([
        df_5a[['p']].assign(test='5a').reset_index(drop=True),
        df_5b[['p']].assign(test='5b').reset_index(drop=True),
    ])
    all_p['q_BH_joint'] = bh_fdr(all_p['p'].values)
    df_5a['q_BH_joint'] = all_p.loc[all_p.test == '5a', 'q_BH_joint'].values
    df_5b['q_BH_joint'] = all_p.loc[all_p.test == '5b', 'q_BH_joint'].values
    df_5a.to_csv(out / 'enrichment_5a_asymmetric.tsv', sep='\t', index=False)
    df_5b.to_csv(out / 'enrichment_5b_symmetric.tsv', sep='\t', index=False)

    # 8) README
    readme = out / 'README.md'
    with open(readme, 'w') as f:
        f.write(f'# LOS enrichment analysis ({args.cohort})\n\n')
        f.write(f'Generated: {datetime.now().isoformat(timespec="seconds")}\n\n')
        f.write('## Parameters\n\n')
        f.write(f'- panel: `{args.panel_long}`\n')
        f.write(f'- cohort: {args.cohort}\n')
        f.write(f'- gate: cv_r² ≥ {args.cv_r2_threshold}'
                + (f' AND test_r > {args.test_r_threshold}' if args.test_r_threshold else '')
                + '\n')
        f.write(f'- proposed model: {args.method_proposed}\n')
        f.write(f'- baseline model: {args.method_baseline}\n\n')
        f.write('## Target sets\n\n')
        for name, path in args.target_set:
            f.write(f'- `{name}` ({len(targets[name])} genes) — `{path}`\n')
        f.write('\n## Outputs\n\n')
        f.write('- `yield_summary.tsv` — counts for G_eligible, G_well^*, G_new^*, G_shared, G_improved\n')
        f.write('- `enrichment_5a_asymmetric.tsv` — query × target Fisher tests (one-sided "greater"); BH-q within 5a + joint BH-q across 5a∪5b\n')
        f.write('- `enrichment_5b_symmetric.tsv` — **HEADLINE** symmetric direct Fisher (G_new^proposed vs G_new^baseline) per target\n')
        f.write('\nSee plan v3 §5 for interpretation.\n')
    print(f'[done] {out}/')


if __name__ == '__main__':
    main()
