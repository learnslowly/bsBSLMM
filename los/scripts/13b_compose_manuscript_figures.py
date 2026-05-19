#!/usr/bin/env python3
"""LOS step 13b — compose manuscript Figure 18 and Figure 19.

Figure 18: LOS yield bars (CA+AA, dual gate) | LOS H2H scatter (CA+AA), 2x2 panel.
Figure 19: LOS TWAS Manhattan (CA+AA × bsbslmm/bslmm) on top, GSEA NES forest
           against curated BMD gene-sets on bottom.

Outputs:
  manuscript/figures/Fig_17_los_yield_h2h.pdf
  manuscript/figures/Fig_18_los_twas_gsea.pdf
"""
import glob
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

PROJECT_ROOT = os.environ.get('PROJECT_ROOT', '/path/to/bsBSLMM')
OUT_DIR = f'{PROJECT_ROOT}/manuscript/figures'

# Pull the canonical NPG palette from the shared style module so this
# script tracks any future palette change centrally.
import sys
sys.path.insert(0, PROJECT_ROOT)
try:
    from bsbslmm._plot_style import METHOD_PALETTE as _SHARED_PALETTE
except Exception:
    _SHARED_PALETTE = None

plt.rcParams.update({
    'font.size': 9, 'pdf.fonttype': 42, 'axes.unicode_minus': False,
    'figure.dpi': 120, 'savefig.bbox': 'tight',
    'axes.spines.top': False, 'axes.spines.right': False,
})


RBAR = {'CA': 0.35, 'AA': 0.43}  # per-cohort matched-power dual-gate bars

METHODS_ORDER = ['bsBSLMM', 'BSLMM', 'TIGAR_DPR', 'LASSO', 'TIGAR_EN', 'BLUP']
# Prefer the shared NPG palette imported above; fall back to a local copy
# only if the shared module could not be loaded.
if _SHARED_PALETTE is not None:
    METHOD_COLOR = {m: _SHARED_PALETTE[m] for m in METHODS_ORDER}
else:
    METHOD_COLOR = {
        'bsBSLMM':   '#e64b35',
        'BSLMM':     '#4dbbd5',
        'LASSO':     '#00a087',
        'BLUP':      '#b9cc98',
        'TIGAR_EN':  '#f39b7f',
        'TIGAR_DPR': '#a15d84',
    }
METHOD_LABEL = {'TIGAR_EN': 'TIGAR EN', 'TIGAR_DPR': 'TIGAR DPR'}


def _disp(m): return METHOD_LABEL.get(m, m)


def fig17_los():
    """LOS predictive comparison: per-method dual-gate yield (top) +
    paired Δ test_r forest (bottom) for bsBSLMM vs every baseline.

    Replaces the earlier bsBSLMM-vs-BSLMM-only layout, which buried the
    larger Δ wins against LASSO/BLUP/TIGAR and mixed a misleading
    cv_pass column where BSLMM has more loose-gate genes.
    """
    panel_path = os.environ.get(
        'PANEL_CSV',
        f'{PROJECT_ROOT}/results/analysis_panel_los_v02/panel_long_all.csv')
    panel = pd.read_csv(panel_path)
    from scipy.stats import wilcoxon

    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.6))

    # ----- Top row: per-method dual-gate yield -----
    for ax, pop in zip(axes[0], ['CA', 'AA']):
        rbar = RBAR[pop]
        sub = panel[panel['pop'] == pop]
        counts = []
        for m in METHODS_ORDER:
            s = sub[sub['method'] == m]
            counts.append(int(((s['cv_pass']) & s['test_eval']
                               & (s['test_r'] > rbar)).sum()))
        x = np.arange(len(METHODS_ORDER))
        ax.bar(x, counts, color=[METHOD_COLOR[m] for m in METHODS_ORDER],
               edgecolor='black', lw=0.4)
        for i, c in enumerate(counts):
            ax.text(i, c, str(c), ha='center', va='bottom', fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels([_disp(m) for m in METHODS_ORDER],
                           rotation=20, ha='right', fontsize=7)
        ax.set_ylabel('# genes (dual-gate-passing)')
        ax.set_title(f'{pop}  —  dual gate: cv_r²≥0.01 AND test_r > {rbar:.2f}',
                     fontsize=8.5, loc='left')

    # ----- Bottom row: paired Δ test_r forest plot -----
    baselines = ['BSLMM', 'TIGAR_DPR', 'LASSO', 'TIGAR_EN', 'BLUP']
    for ax, pop in zip(axes[1], ['CA', 'AA']):
        rbar = RBAR[pop]
        sub = panel[(panel['pop'] == pop) & panel['cv_pass']
                    & panel['test_eval'] & (panel['test_r'] > rbar)]
        bb = sub[sub['method'] == 'bsBSLMM'][['gene_id', 'test_r']].rename(
            columns={'test_r': 'tr_bb'})
        rng = np.random.default_rng(0)
        deltas, cis, pvals, ns = [], [], [], []
        for m in baselines:
            bs = sub[sub['method'] == m][['gene_id', 'test_r']].rename(
                columns={'test_r': 'tr_bs'})
            mer = bb.merge(bs, on='gene_id', how='inner')
            if len(mer) < 5:
                deltas.append(np.nan); cis.append((np.nan, np.nan))
                pvals.append(np.nan); ns.append(0); continue
            d = (mer.tr_bb - mer.tr_bs).values
            deltas.append(float(d.mean()))
            ns.append(len(d))
            boot = rng.choice(d, size=(1000, len(d)), replace=True).mean(axis=1)
            cis.append((float(np.quantile(boot, 0.025)),
                        float(np.quantile(boot, 0.975))))
            try:
                _, p = wilcoxon(d, zero_method='wilcox',
                                alternative='two-sided')
            except ValueError:
                p = np.nan
            pvals.append(float(p))
        y = np.arange(len(baselines))[::-1]
        ax.axvline(0, color='black', lw=0.6)
        for yi, d_mean, (lo, hi), pv, n in zip(y, deltas, cis, pvals, ns):
            ax.plot([lo, hi], [yi, yi], '-', color='0.4', lw=1.2)
            ax.plot(d_mean, yi, 'o', color=METHOD_COLOR['bsBSLMM'],
                    markeredgecolor='black', markeredgewidth=0.5, ms=7)
            sig = (' ***' if pv < 1e-6 else
                   ' **'  if pv < 1e-3 else
                   ' *'   if pv < 0.05 else '')
            ax.text(max(hi, d_mean) + 0.003, yi,
                    f'  Δ={d_mean:+.4f}  p={pv:.1e}{sig}  (n={n})',
                    va='center', ha='left', fontsize=6.5)
        ax.set_yticks(y)
        ax.set_yticklabels([f'vs {_disp(m)}' for m in baselines], fontsize=7.5)
        ax.set_xlabel('Paired Δ test r  (bsBSLMM − baseline)')
        ax.set_title(f'{pop}  —  paired Wilcoxon at dual gate (r_bar={rbar:.2f})',
                     fontsize=8.5, loc='left')
        ax.grid(axis='x', alpha=0.3, lw=0.4)
        xlim = ax.get_xlim()
        ax.set_xlim(xlim[0], xlim[1] + 0.04)

    fig.tight_layout()
    fig.savefig(f'{OUT_DIR}/Fig_17_los_yield_h2h.pdf')
    plt.close(fig)
    print(f'  -> {OUT_DIR}/Fig_17_los_yield_h2h.pdf')


def fig18_los():
    # Top row: 4 Manhattan panels (CA bsbslmm, CA bslmm, AA bsbslmm, AA bslmm)
    # Bottom row: GSEA NES forest (one panel) for 4 (pop,method) × 3 gene sets
    fig = plt.figure(figsize=(10, 8))
    gs = fig.add_gridspec(3, 4, height_ratios=[2, 2, 3])

    pairs = [('CA', 'bsbslmm'), ('CA', 'bslmm'), ('AA', 'bsbslmm'), ('AA', 'bslmm')]
    for i, (pop, method) in enumerate(pairs):
        ax = fig.add_subplot(gs[i // 2, i % 2 * 2:(i % 2 * 2 + 2)])
        p = f'{PROJECT_ROOT}/results/spredixcan_los_gc/los_{pop}_{method}_morris_bmd.csv'
        if not os.path.exists(p):
            ax.text(0.5, 0.5, 'missing', transform=ax.transAxes, ha='center'); continue
        df = pd.read_csv(p)
        df = df.dropna(subset=['pvalue']).copy()
        # Clip p at 1e-50 (-log10 = 50) so a handful of 1e-300 underflows
        # don't blow the y-axis up and squash the bulk of the data.
        # Anything below 1e-50 is in "extremely significant" territory —
        # the exact value isn't meaningful for visual comparison.
        df['neg_log10_p'] = -np.log10(df['pvalue'].clip(lower=1e-50))
        df = df.sort_values('gene').reset_index(drop=True)
        df['order'] = np.arange(len(df))
        ax.scatter(df['order'], df['neg_log10_p'], s=2, c='#4dbbd5',
                   rasterized=True, alpha=0.6)
        bonf = -np.log10(0.05 / max(len(df), 1))
        ax.axhline(bonf, color='#e64b35', linewidth=0.6, linestyle='--')
        # Hit count uses the original (un-clipped) p-values
        hits = int((df['pvalue'] < 0.05 / len(df)).sum())
        ax.set_title(f'{pop} {method}  ({hits} Bonferroni hits @ λGC=1)', fontsize=8, loc='left')
        ax.set_ylabel('-log10 p')
        ax.set_ylim(0, 55)   # uniform y-axis across all 4 Manhattan panels
        if i // 2 == 1:
            ax.set_xlabel('genes (gene-id order)')

    # GSEA NES forest in bottom row
    ax = fig.add_subplot(gs[2, :])
    sets_order = ['G_BMD-TWAS-coloc', 'G_Morris-BMD', 'G_LOS-SV-BMD-combined', 'G_LOS-SV-TWAS']
    set_y_pos = {s: -i for i, s in enumerate(sets_order)}
    # CA pair → BSLMM cyan family; AA pair → bsBSLMM red family.
    colors = {'CA_bsbslmm': '#4dbbd5', 'CA_bslmm': '#a4ddec',
              'AA_bsbslmm': '#e64b35', 'AA_bslmm': '#f4a89c'}
    offset_step = 0.18
    for i_pm, (pop, method) in enumerate(pairs):
        d = f'{PROJECT_ROOT}/results/gsea_los/{pop}_{method}/custom.csv'
        if not os.path.exists(d):
            continue
        df = pd.read_csv(d)
        key = f'{pop}_{method}'
        offset = (i_pm - 1.5) * offset_step
        for _, r in df.iterrows():
            if r['Term'] not in set_y_pos:
                continue
            y = set_y_pos[r['Term']] + offset
            ax.scatter(r['NES'], y, s=40, color=colors[key], edgecolor='black', linewidth=0.4, zorder=3)
            ax.text(r['NES'] + 0.05 * np.sign(r['NES'] if r['NES'] != 0 else 1), y,
                    f'q={r["FDR q-val"]:.2g}', fontsize=6, va='center', zorder=4)
    ax.axvline(0, color='black', linewidth=0.5)
    ax.set_yticks([set_y_pos[s] for s in sets_order])
    ax.set_yticklabels([s.replace('G_', '') for s in sets_order])
    ax.set_xlabel('Normalised Enrichment Score (NES)')
    ax.set_title('GSEA against curated BMD gene sets — preranked on signed genomic-controlled Z',
                 fontsize=9, loc='left')
    # legend
    from matplotlib.lines import Line2D
    leg = [Line2D([0], [0], marker='o', color='w', markerfacecolor=c, markersize=8,
                  markeredgecolor='black', markeredgewidth=0.4, label=k)
           for k, c in colors.items()]
    ax.legend(handles=leg, fontsize=7, loc='lower left', ncol=4)
    ax.set_xlim(-2.3, 0.3)
    ax.grid(axis='x', linestyle=':', alpha=0.4)

    fig.tight_layout()
    fig.savefig(f'{OUT_DIR}/Fig_18_los_twas_gsea.pdf')
    plt.close(fig)
    print(f'  -> {OUT_DIR}/Fig_18_los_twas_gsea.pdf')


def main():
    # The Fig 17/18 LOS panels (yield+H2H, TWAS+GSEA) are not referenced
    # by the manuscript or supplementary — the LOS results are reported
    # via Tables S8a/S8b/S8c/S9. The plotting functions are retained for
    # ad-hoc inspection but are not invoked by default. Set
    # MAKE_LOS_FIGS=1 to re-enable.
    if not os.environ.get('MAKE_LOS_FIGS'):
        print('LOS figure composition skipped (MAKE_LOS_FIGS not set).')
        return
    os.makedirs(OUT_DIR, exist_ok=True)
    fig17_los()
    fig18_los()


if __name__ == '__main__':
    main()
