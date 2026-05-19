#!/usr/bin/env python3
"""Recompute LOS paired H2H at per-cohort matched-power dual gate.

Loads results/analysis_panel_los_v02/panel_long_all.csv and computes paired
Wilcoxon bsBSLMM vs each of {BSLMM, LASSO, BLUP, TIGAR_EN, TIGAR_DPR} per
population at:
  - CV-only gate: cv_r² ≥ 0.01
  - Matched-power dual gate: cv_r² ≥ 0.01 AND test_r > r_bar_pop
    where r_bar_CA = 0.35 (n_test=52 median, 2-sided p≈0.011)
          r_bar_AA = 0.43 (n_test=33 median, 2-sided p≈0.013)

Output: results/analysis_panel_los_v02/los_h2h_matched_power.md
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '/path/to/bsBSLMM')
PANEL_CSV = f'{PROJECT_ROOT}/results/analysis_panel_los_v02/panel_long_all.csv'
OUT_MD = f'{PROJECT_ROOT}/results/analysis_panel_los_v02/los_h2h_matched_power.md'

R_BAR = {'CA': 0.35, 'AA': 0.43}
CV_GATE = 0.01

BASELINES = ['BSLMM', 'LASSO', 'BLUP', 'TIGAR_EN', 'TIGAR_DPR']
LINES = []


def _paired(focal: np.ndarray, base: np.ndarray, label: str) -> str:
    d = focal - base
    d = d[~(np.isnan(focal) | np.isnan(base))]
    if d.size < 5:
        return f'| {label} | {d.size} | — | — | — | — | — | — |'
    wins = int(np.sum(d > 0))
    try:
        _, p = wilcoxon(d, zero_method='wilcox', alternative='two-sided')
    except Exception:
        p = float('nan')
    return (f'| {label} | {d.size} | {float(focal[~np.isnan(focal) & ~np.isnan(base)].mean()):.4f} '
            f'| {float(base[~np.isnan(focal) & ~np.isnan(base)].mean()):.4f} '
            f'| {float(d.mean()):+.4f} | {float(np.median(d)):+.4f} | {wins} '
            f'| {wins/d.size*100:.1f}% | {p:.3g} |')


def main():
    df = pd.read_csv(PANEL_CSV)
    print(f'loaded {len(df):,} rows from {PANEL_CSV}', flush=True)
    LINES.append('# LOS — paired Wilcoxon at per-cohort matched-power dual gate')
    LINES.append('')
    LINES.append('Per-cohort r_bar chosen so the two-sided correlation p at the cohort median '
                 'n_test matches the GEUVADIS reference (test_r>0.4 at n=40, p≈0.011): '
                 'CA r_bar=0.35 (median n_test=52, p≈0.011), AA r_bar=0.43 (median n_test=33, p≈0.013).')
    LINES.append('')

    for pop in ('CA', 'AA'):
        rbar = R_BAR[pop]
        sub = df[df['pop'] == pop]
        for gate_label, gate_fn in [
            ('CV-only (cv_r²≥0.01)',
             lambda d: d['cv_pass']),
            (f'Matched-power dual (cv_r²≥0.01 AND test_r>{rbar})',
             lambda d: d['cv_pass'] & d['test_eval'] & (d['test_r'] > rbar)),
        ]:
            picked = sub[gate_fn(sub)]
            wide = picked.pivot_table(
                index='gene_id', columns='method', values='test_r',
                aggfunc='first').reset_index()

            LINES.append(f'## pop={pop} — gate: {gate_label}')
            LINES.append('')
            LINES.append('| comparison | n_shared | mean bsBSLMM | mean baseline | mean Δ | median Δ | bsBSLMM wins | win % | Wilcoxon p |')
            LINES.append('|---|---:|---:|---:|---:|---:|---:|---:|---|')

            if 'bsBSLMM' not in wide.columns:
                LINES.append('| (no bsBSLMM column) | — | — | — | — | — | — | — | — |')
                LINES.append('')
                continue
            focal = wide['bsBSLMM'].to_numpy()
            for b in BASELINES:
                if b not in wide.columns:
                    LINES.append(f'| bsBSLMM vs {b} | (no col) | — | — | — | — | — | — | — |')
                    continue
                base = wide[b].to_numpy()
                # Restrict to genes where both methods have non-NaN test_r at this gate
                LINES.append(_paired(focal, base, f'bsBSLMM vs {b}'))
            LINES.append('')

        # Yield counts per method at the matched-power gate
        yield_lines = []
        yield_lines.append(f'### {pop} yield (matched-power dual gate, r_bar={rbar})')
        yield_lines.append('')
        yield_lines.append('| method | dual_gate_n | cv_pass_n | retention |')
        yield_lines.append('|---|---:|---:|---:|')
        for m in ['bsBSLMM'] + BASELINES:
            sm = sub[sub['method'] == m]
            cvp = int(sm['cv_pass'].sum())
            dual = int(((sm['cv_pass']) & (sm['test_eval']) & (sm['test_r'] > rbar)).sum())
            ret = (dual / cvp * 100) if cvp > 0 else float('nan')
            yield_lines.append(f'| {m} | {dual} | {cvp} | {ret:.1f}% |')
        yield_lines.append('')
        LINES.extend(yield_lines)

    os.makedirs(os.path.dirname(OUT_MD), exist_ok=True)
    with open(OUT_MD, 'w') as fh:
        fh.write('\n'.join(LINES) + '\n')
    print(f'wrote {OUT_MD}')
    print('\n'.join(LINES))


if __name__ == '__main__':
    main()
