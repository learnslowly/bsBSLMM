#!/usr/bin/env python3
"""Genome-wide cross-method comparison.

For each autosome 1..22, gather per-gene cv_r² and test_r for:
    bsBSLMM (our model)
    BSLMM (matched-MCMC schedule, 2500/2500)
    LASSO
    BLUP
    TIGAR EN  (cached, $TIGAR_ROOT/results/)
    TIGAR DPR (cached, $TIGAR_ROOT/results/, VB mode)

External-data paths come from ``bsbslmm.paths`` (which itself reads
``$DATA_DIR`` and ``$TIGAR_ROOT`` per README §1) — no literal ``${VAR}``
strings or hard-coded HPC paths in this file.

Output: a benchmark_report.md with yield / mean test_r / threshold counts /
LD-stratified means / head-to-head Wilcoxon vs BSLMM, plus panel_long.csv
for downstream plotting.
"""
import argparse, glob, json, os, sys
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bsbslmm.paths import (
    tigar_results_root, tigar_geneinfo, tigar_pred_grex, geuvadis_expr_test,
)

CHRS_DEFAULT = list(range(1, 23))
HLA_CHR, HLA_START, HLA_END = 6, 28_510_020, 33_480_577


def _load_csv_kv(path, key='gene_id', val='cv_avg_r'):
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path)
    if key not in df.columns or val not in df.columns:
        return {}
    return dict(zip(df[key], df[val]))


def load_bsbslmm_per_chr(chrom, csv_path, test_dir):
    """Return DataFrame[gene_id, cv_r, test_r] for our bsBSLMM model on chr."""
    rows = []
    if os.path.exists(csv_path):
        cv = pd.read_csv(csv_path)
        cv_col = 'cv_avg_r'
        if cv_col not in cv.columns:
            return pd.DataFrame(columns=['gene_id', 'cv_r', 'test_r'])
        cv_dict = dict(zip(cv['gene_id'], cv[cv_col]))
    else:
        cv_dict = {}
    test_dict = {}
    for f in glob.glob(os.path.join(test_dir, f'chr{chrom}', '*',
                                    'test_results.json')):
        try:
            d = json.load(open(f))
            if d.get('status') == 'success':
                gid = d.get('gene_id') or os.path.basename(os.path.dirname(f))
                test_dict[gid] = d.get('test_pearson_r',
                                       d.get('pearson_r', d.get('r', np.nan)))
        except Exception:
            pass
    all_genes = set(cv_dict) | set(test_dict)
    for g in all_genes:
        rows.append({
            'gene_id': g,
            'cv_r': cv_dict.get(g, np.nan),
            'test_r': test_dict.get(g, np.nan),
        })
    return pd.DataFrame(rows)


def load_baseline_per_chr(chrom, cv_dir, test_dir):
    """Load LASSO/BLUP/BSLMM-style outputs (per-gene cv_results.json +
    test_results.json)."""
    cv_dict = {}
    for f in glob.glob(os.path.join(cv_dir, f'chr{chrom}', '*',
                                    'cv_results.json')):
        try:
            d = json.load(open(f))
            gid = d.get('gene_id') or os.path.basename(os.path.dirname(f))
            # Baseline writers (BSLMM/LASSO/BLUP) emit `avg_r_cv` (mean fold
            # Pearson r, raw — can be negative). The `cv_avg_r` key is what
            # bsBSLMM's CSV uses; we look for both since this loader is shared.
            # Critically, `avg_r2_cv` is a *squared* r² and must be the last
            # fallback only — the downstream gate squares cv_r once more.
            cv_dict[gid] = d.get('cv_avg_r',
                                 d.get('avg_r_cv',
                                       d.get('cv_r2', np.nan)))
        except Exception:
            pass
    test_dict = {}
    for f in glob.glob(os.path.join(test_dir, f'chr{chrom}', '*',
                                    'test_results.json')):
        try:
            d = json.load(open(f))
            if d.get('status') == 'success':
                gid = d.get('gene_id') or os.path.basename(os.path.dirname(f))
                test_dict[gid] = d.get('test_pearson_r',
                                       d.get('pearson_r', d.get('r', np.nan)))
        except Exception:
            pass
    all_genes = set(cv_dict) | set(test_dict)
    return pd.DataFrame([{'gene_id': g,
                          'cv_r': cv_dict.get(g, np.nan),
                          'test_r': test_dict.get(g, np.nan)}
                         for g in all_genes])


def load_tigar_per_chr(chrom, upper, expr_test_path):
    """Load TIGAR EN or DPR for one chromosome.

    Reads cv_r2 from CHR{N}_{METHOD}_GeneInfo.txt (column 'CVR2') and
    computes test_r from CHR{N}_Pred_GReX.txt vs the held-out expr test
    file. Path layout is resolved through ``bsbslmm.paths`` (anchored on
    the ``TIGAR_ROOT`` env var).
    """
    info_path = tigar_geneinfo(upper, chrom)
    if not info_path.exists():
        return pd.DataFrame(columns=['gene_id', 'cv_r', 'test_r'])
    info = pd.read_csv(info_path, sep='\t')
    cv_dict = dict(zip(info['TargetID'], info.get('CVR2', pd.Series(np.nan))))
    pred_path = tigar_pred_grex(upper, chrom)
    test_dict = {}
    if pred_path.exists() and os.path.exists(expr_test_path):
        try:
            pred = pd.read_csv(pred_path, sep='\t')
            obs = pd.read_csv(expr_test_path, sep='\t')
            pred_id_col = 'TargetID' if 'TargetID' in pred.columns else pred.columns[0]
            obs_id_col = 'TargetID' if 'TargetID' in obs.columns else obs.columns[0]
            sample_cols_p = [c for c in pred.columns
                             if c not in {'CHROM', 'GeneStart', 'GeneEnd',
                                          'TargetID', 'GeneName'}]
            sample_cols_o = [c for c in obs.columns
                             if c not in {'CHROM', 'GeneStart', 'GeneEnd',
                                          'TargetID', 'GeneName'}]
            common_samples = [s for s in sample_cols_p if s in sample_cols_o]
            for _, row in pred.iterrows():
                gid = row[pred_id_col]
                obs_row = obs[obs[obs_id_col] == gid]
                if len(obs_row) == 0 or len(common_samples) < 5:
                    continue
                p_vec = pd.to_numeric(row[common_samples], errors='coerce').values
                o_vec = pd.to_numeric(obs_row[common_samples].iloc[0],
                                      errors='coerce').values
                m = np.isfinite(p_vec) & np.isfinite(o_vec)
                if m.sum() < 5 or np.std(p_vec[m]) < 1e-10:
                    continue
                test_dict[gid] = float(np.corrcoef(p_vec[m], o_vec[m])[0, 1])
        except Exception as e:
            print(f'  TIGAR {upper} chr{chrom} test_r failed: {e}',
                  file=sys.stderr)
    all_genes = set(cv_dict) | set(test_dict)
    return pd.DataFrame([{'gene_id': g,
                          'cv_r': cv_dict.get(g, np.nan),
                          'test_r': test_dict.get(g, np.nan)}
                         for g in all_genes])


def load_meta_per_chr(chrom, data_dir):
    rows = []
    for f in glob.glob(os.path.join(data_dir, f'chr{chrom}', '*',
                                    'gene_info.json')):
        try:
            d = json.load(open(f))
            rows.append({
                'gene_id': d['gene_id'], 'chrom': d.get('chrom', chrom),
                'gene_start': d.get('gene_start'), 'gene_end': d.get('gene_end'),
                'p': d.get('p'),
                'avg_ld': d.get('mean_within_block_ld', 0.0),
                'n_blocks': d.get('n_blocks', 0),
            })
        except Exception:
            pass
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--chrs', type=int, nargs='+', default=CHRS_DEFAULT)
    ap.add_argument('--cv_threshold', type=float, default=0.01,
                    help='cv_r² gate for "fittable" yield. Default 0.01 matches '
                         'the TIGAR paper (Nagpal et al. 2019, AJHG): '
                         '"output significant imputation models with CV R2 > 0.01".')
    ap.add_argument('--test_r_threshold', type=float, default=None,
                    help='Optional held-out test_r gate for "well-predicted" '
                         'yield (manuscript dual gate). With ~40-sample test '
                         'cohort, test_r>0.4 corresponds to two-sided p~0.01.')
    ap.add_argument('--data_dir', default='data/real_G')
    # External-path defaults resolve through bsbslmm.paths (anchored on
    # $TIGAR_ROOT and $DATA_DIR per README §1) — no literal ``${VAR}``
    # placeholder strings reach argparse. Override the env vars to relocate.
    ap.add_argument('--expr_test_template',
                    default=None,
                    help='Override per-chr GEUVADIS test expression path '
                         '(default uses bsbslmm.paths.geuvadis_expr_test).')
    ap.add_argument('--output_dir', default='results/benchmark_G/analysis_panel')
    args = ap.parse_args()
    if args.test_r_threshold is not None and \
       args.output_dir == 'results/benchmark_G/analysis_panel':
        args.output_dir = (f'results/benchmark_G/analysis_panel_t'
                           f'{int(args.test_r_threshold*100):02d}')
    os.makedirs(args.output_dir, exist_ok=True)

    long_rows = []
    for chrom in args.chrs:
        print(f'=== chr{chrom} ===', flush=True)
        meta = load_meta_per_chr(chrom, args.data_dir)

        # bsBSLMM (canonical) per-chr CV summary + test inferences
        cv_csv = f'results/benchmark_G/bsbslmm_chr{chrom}.csv'
        test_dir = f'results/benchmark_G/bsbslmm_test_chr{chrom}'
        bs = load_bsbslmm_per_chr(chrom, cv_csv, test_dir)
        print(f'  bsBSLMM: {len(bs)} genes')
        for _, r in bs.iterrows():
            long_rows.append({'method': 'bsBSLMM', 'chrom': chrom,
                              'gene_id': r['gene_id'],
                              'cv_r': r['cv_r'], 'test_r': r['test_r']})

        # BSLMM
        bslmm = load_baseline_per_chr(
            chrom,
            'results/benchmark_G/bslmm_cv',
            'results/benchmark_G/bslmm_test')
        print(f'  BSLMM: {len(bslmm)} genes')
        for _, r in bslmm.iterrows():
            long_rows.append({'method': 'BSLMM', 'chrom': chrom,
                              'gene_id': r['gene_id'],
                              'cv_r': r['cv_r'], 'test_r': r['test_r']})

        # LASSO
        lasso = load_baseline_per_chr(
            chrom,
            'results/benchmark_G/lasso_cv',
            'results/benchmark_G/lasso_test')
        print(f'  LASSO: {len(lasso)} genes')
        for _, r in lasso.iterrows():
            long_rows.append({'method': 'LASSO', 'chrom': chrom,
                              'gene_id': r['gene_id'],
                              'cv_r': r['cv_r'], 'test_r': r['test_r']})

        # BLUP
        blup = load_baseline_per_chr(
            chrom,
            'results/benchmark_G/blup_cv',
            'results/benchmark_G/blup_test')
        print(f'  BLUP: {len(blup)} genes')
        for _, r in blup.iterrows():
            long_rows.append({'method': 'BLUP', 'chrom': chrom,
                              'gene_id': r['gene_id'],
                              'cv_r': r['cv_r'], 'test_r': r['test_r']})

        # TIGAR EN — paths resolved through bsbslmm.paths (anchored on
        # $TIGAR_ROOT and $DATA_DIR). The CLI override --expr_test_template
        # still works for users who want a non-default test-expression
        # location; otherwise we use the env-anchored default.
        if args.expr_test_template:
            expr_test = args.expr_test_template.format(chr=chrom)
        else:
            expr_test = str(geuvadis_expr_test(chrom))
        ten = load_tigar_per_chr(chrom, 'EN', expr_test)
        print(f'  TIGAR EN: {len(ten)} genes')
        for _, r in ten.iterrows():
            long_rows.append({'method': 'TIGAR_EN', 'chrom': chrom,
                              'gene_id': r['gene_id'],
                              'cv_r': r['cv_r'], 'test_r': r['test_r']})

        # TIGAR DPR
        tdpr = load_tigar_per_chr(chrom, 'DPR', expr_test)
        print(f'  TIGAR DPR: {len(tdpr)} genes')
        for _, r in tdpr.iterrows():
            long_rows.append({'method': 'TIGAR_DPR', 'chrom': chrom,
                              'gene_id': r['gene_id'],
                              'cv_r': r['cv_r'], 'test_r': r['test_r']})

    long = pd.DataFrame(long_rows)
    # cv_r is "cv_avg_r" for bsBSLMM/BSLMM/LASSO/BLUP, "CVR2" for TIGAR — they
    # are not directly comparable. Treat as per-method threshold.
    # For simplicity define cv_pass = cv_r > sqrt(cv_threshold) (so cv_r²>0.05)
    # for r-style; for TIGAR which gives r², use directly.
    long['cv_pass'] = (long['cv_r'].pow(2) >= args.cv_threshold) | \
                       ((long['method'].str.startswith('TIGAR')) &
                        (long['cv_r'] >= args.cv_threshold))
    if args.test_r_threshold is not None:
        long['cv_pass'] = long['cv_pass'] & long.test_r.notna() & \
                          (long['test_r'] > args.test_r_threshold)
    long.to_csv(os.path.join(args.output_dir, 'panel_long.csv'), index=False)
    print(f'Wrote {os.path.join(args.output_dir, "panel_long.csv")}: '
          f'{len(long)} rows')

    # Yield + summary table
    R = []
    R.append('# Genome-wide cross-method comparison (matched MCMC)')
    R.append('')
    gate_str = f'cv threshold cv_r²≥{args.cv_threshold}'
    if args.test_r_threshold is not None:
        gate_str += f' AND test_r>{args.test_r_threshold} (dual gate)'
    R.append(f'Chromosomes: {", ".join("chr"+str(c) for c in args.chrs)}; ' + gate_str)
    R.append(f'Methods: bsBSLMM (our model), BSLMM (n_burn=2500, n_sample=2500), '
             f'LASSO, BLUP, TIGAR EN, TIGAR DPR (cached VB)')
    R.append('')

    DISPLAY = {'bsBSLMM': 'bsBSLMM', 'BSLMM': 'BSLMM', 'LASSO': 'LASSO',
               'BLUP': 'BLUP', 'TIGAR_EN': 'TIGAR EN', 'TIGAR_DPR': 'TIGAR DPR'}

    chr_headers = ' | '.join(f'chr{c}' for c in args.chrs)
    chr_aligns  = ' | '.join('---:' for _ in args.chrs)

    R.append('## Yield (passing genes per chr per method)')
    R.append('')
    R.append(f'| method | {chr_headers} | TOTAL |')
    R.append(f'|---| {chr_aligns} |---:|')
    for m in ['bsBSLMM', 'BSLMM', 'LASSO', 'BLUP', 'TIGAR_EN', 'TIGAR_DPR']:
        cells = []
        total = 0
        for c in args.chrs:
            sub = long[(long.method==m) & (long.chrom==c) & long.cv_pass]
            cells.append(str(len(sub)))
            total += len(sub)
        cells.append(str(total))
        R.append(f'| {DISPLAY[m]} | ' + ' | '.join(cells) + ' |')

    R.append('')
    R.append('## Mean test_r among CV-passing (per chr per method)')
    R.append('')
    R.append(f'| method | {chr_headers} | OVERALL |')
    R.append(f'|---| {chr_aligns} |---:|')
    for m in ['bsBSLMM', 'BSLMM', 'LASSO', 'BLUP', 'TIGAR_EN', 'TIGAR_DPR']:
        cells = []
        all_t = []
        for c in args.chrs:
            sub = long[(long.method==m) & (long.chrom==c) & long.cv_pass &
                       long.test_r.notna()]
            if len(sub):
                cells.append(f'{sub.test_r.mean():.4f}')
                all_t.extend(sub.test_r.tolist())
            else:
                cells.append('—')
        cells.append(f'{np.mean(all_t):.4f}' if all_t else '—')
        R.append(f'| {DISPLAY[m]} | ' + ' | '.join(cells) + ' |')

    R.append('')
    R.append('## Head-to-head: bsBSLMM vs BSLMM on shared CV-passing genes')
    R.append('')
    R.append('| chr | n_shared | bsBSLMM wins | mean Δ test_r | Wilcoxon p |')
    R.append('|---|---:|---:|---:|---:|')
    bs_pass = long[(long.method=='bsBSLMM') & long.cv_pass &
                   long.test_r.notna()][['gene_id','chrom','test_r']]
    bl_pass = long[(long.method=='BSLMM') & long.cv_pass &
                   long.test_r.notna()][['gene_id','chrom','test_r']]
    overall = []
    for c in args.chrs:
        bsc = bs_pass[bs_pass.chrom==c].rename(columns={'test_r':'bsBSLMM'})
        blc = bl_pass[bl_pass.chrom==c].rename(columns={'test_r':'bslmm'})
        h2h = bsc.merge(blc, on=['gene_id','chrom'])
        if len(h2h) < 5:
            R.append(f'| chr{c} | {len(h2h)} | — | — | — |')
            continue
        h2h['delta'] = h2h.bsBSLMM - h2h.bslmm
        wins = (h2h.delta > 0).sum()
        try:
            _, p = wilcoxon(h2h.bsBSLMM, h2h.bslmm)
        except Exception:
            p = np.nan
        R.append(f'| chr{c} | {len(h2h)} | {wins} ({100*wins/len(h2h):.1f}%) | '
                 f'{h2h.delta.mean():+.4f} | {p:.3e} |')
        overall.append(h2h)
    if overall:
        all_h2h = pd.concat(overall, ignore_index=True)
        wins = (all_h2h.delta > 0).sum()
        try:
            _, p = wilcoxon(all_h2h.bsBSLMM, all_h2h.bslmm)
        except Exception:
            p = np.nan
        R.append(f'| **OVERALL** | **{len(all_h2h)}** | '
                 f'**{wins} ({100*wins/len(all_h2h):.1f}%)** | '
                 f'**{all_h2h.delta.mean():+.4f}** | **{p:.3e}** |')

    out = os.path.join(args.output_dir, 'benchmark_report.md')
    with open(out, 'w') as f:
        f.write('\n'.join(R) + '\n')
    print('\n'.join(R))
    print()
    print(f'Wrote {out}')


if __name__ == '__main__':
    main()
