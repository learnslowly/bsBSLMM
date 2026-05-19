#!/usr/bin/env python3
"""Generate manuscript figures from result CSVs.

Each figure is independent — runs only if its input CSV exists.

Outputs into manuscript/figures/.
"""
import os, sys, json, glob
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from bsbslmm._plot_style import (
    apply_style, METHOD_PALETTE, color, panel_label, disp,
    WIDTH_SINGLE, WIDTH_DOUBLE,
)
from bsbslmm.paths import method_fulldev_dir, method_test_dir, gene_data_dir
import glob, json as _json

apply_style()

# Figure rendering can be redirected to a parallel "figures_t40" tree by
# setting environment variables before invocation. This keeps the canonical
# CV-only figures untouched while producing held-out-filtered analogues.
#   ANALYSIS_PANEL_DIR     — path prefix for panel/ablation csv inputs
#                            (default 'results/benchmark_G/analysis_panel')
#   ANALYSIS_ABLATION_DIR  — same for ablation_long.csv
#                            (default 'results/benchmark_G/analysis_ablation')
#   FIGURES_OUT_DIR        — output directory for the .pdf figures
#                            (default 'manuscript/figures')
ANALYSIS_PANEL_DIR    = os.environ.get('ANALYSIS_PANEL_DIR',
                                       'results/benchmark_G/analysis_panel')
ANALYSIS_ABLATION_DIR = os.environ.get('ANALYSIS_ABLATION_DIR',
                                       'results/benchmark_G/analysis_ablation')
OUT_DIR = os.environ.get('FIGURES_OUT_DIR', 'manuscript/figures')
os.makedirs(OUT_DIR, exist_ok=True)


# =============================================================================
# Figure 1 — bsBSLMM architecture schematic
# =============================================================================
CV_THRESHOLD = 0.01  # matches panel_compare.py + TIGAR paper convention
# Held-out test_r threshold: yields and H2H comparisons in the manuscript
# (Table 1, Table 2) use cv_r²≥0.01 ∩ test_r>0.4. Default to 0.4 so the
# figures match the tables out of the box. Set TEST_R_THRESHOLD=0 (or any
# value ≤0) to fall back to the CV-only filter.
_TR = os.environ.get('TEST_R_THRESHOLD')
if _TR is None:
    TEST_R_THRESHOLD = 0.4
else:
    _v = float(_TR)
    TEST_R_THRESHOLD = _v if _v > 0 else None

def fig01_architecture():
    """Single-panel methods schematic showing the hierarchical sparse prior:
    cis-window → LD blocks → block gate z_b → SNP gate γ_j with TSS-aware
    inclusion prior π_{s,j}=σ(α+β a_j) → effect β_j (slab) + polygenic g.

    Hand-drawn-style boxes laid out left-to-right; no real data — purely a
    methods overview.  Generated programmatically so the schematic always
    matches the canonical bsBSLMM branding (no obsolete RB-SMM legacy).
    """
    import matplotlib.patches as mpatches
    # Canvas is 5.0" tall (was 4.0"), and ylim extends to 66 (was 62), so
    # that the per-line text height at fontsize 7-9 occupies a smaller
    # fraction of each data unit. This lets the block-tier captions
    # (cis-window subtitle, Bernoulli formula) sit a comfortable distance
    # above the per-block z-labels without crowding.
    fig, ax = plt.subplots(figsize=(WIDTH_DOUBLE, 5.0),
                           constrained_layout=True)
    ax.set_xlim(0, 100); ax.set_ylim(0, 66)
    ax.set_axis_off()

    def box(x, y, w, h, text, color='#fde68a', edgecolor='black',
            fontsize=8, fontweight='normal', pad=0.6):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle=f'round,pad={pad}',
            linewidth=0.8, edgecolor=edgecolor, facecolor=color)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha='center', va='center',
                fontsize=fontsize, fontweight=fontweight)

    def arrow(x1, y1, x2, y2, **kw):
        defaults = dict(arrowstyle='->', lw=0.8, color='black',
                        shrinkA=2, shrinkB=2)
        defaults.update(kw)
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1), arrowprops=defaults)

    # ---- Tier 1: cis-window with LD blocks (top, full width) ----
    # The cis-window is ±1 Mb *around* the TSS, so the TSS sits at the
    # centre (x=50) and the window extends symmetrically from -1 Mb on
    # the left to +1 Mb on the right. Three illustrative blocks are
    # shown on each side of the TSS — z_1..z_3 upstream, z_{B-2}..z_B
    # downstream — with short dashed continuations either side of the
    # TSS marker to signal the (unshown) middle blocks. The TSS-distance
    # prior favours TSS-proximal SNPs, so the schematic puts most active
    # blocks near the TSS and the inactive blocks at the periphery.
    block_y, block_h = 48, 6
    # Uniform gaps of 2 data-units between adjacent blocks on each side,
    # and the upstream/downstream triplets mirror each other around TSS at
    # x=50 so the schematic reads as bilaterally symmetric.
    block_xs = [(4, 10), (16, 10), (28, 12),   # z_1, z_2, z_3 (upstream)
                (60, 12), (74, 10), (86, 10)]  # z_{B-2}, z_{B-1}, z_B (downstream)
    z_active = [False, True, True, True, False, True]
    z_subscripts = ['1', '2', '3', 'B-2', 'B-1', 'B']
    ACTIVE_BLOCK = '#e64b35'   # NPG red (same family as the methods palette)
    INACTIVE_BLOCK = '#e5e7eb'
    ACTIVE_BLOCK_LABEL = '#a8362b'
    for (x, w), z_on, sub in zip(block_xs, z_active, z_subscripts):
        c = ACTIVE_BLOCK if z_on else INACTIVE_BLOCK
        box(x, block_y, w, block_h, '', color=c, edgecolor='#374151',
            fontsize=7)
        zlabel = (f'$z_{{{sub}}}\\!=\\!1$' if z_on
                  else f'$z_{{{sub}}}\\!=\\!0$')
        ax.text(x + w/2, block_y + block_h + 1.5, zlabel,
                ha='center', va='bottom', fontsize=7,
                color=ACTIVE_BLOCK_LABEL if z_on else '#6b7280')
    # "⋯" markers either side of the TSS, reading as "and many more LD
    # blocks". Symmetric placement carries the continuation.
    ax.text(45, block_y + block_h/2, r'$\cdots$',
            ha='center', va='center', fontsize=9, color='#6b7280')
    ax.text(55, block_y + block_h/2, r'$\cdots$',
            ha='center', va='center', fontsize=9, color='#6b7280')
    # TSS marker: short vertical line spanning the block strip + label.
    ax.plot([50, 50], [block_y - 1, block_y + block_h + 1],
            color='black', lw=1.2)
    ax.text(50, block_y - 1.6, 'TSS', ha='center', va='top',
            fontsize=7, color='black', fontweight='bold')
    # Block-level caption: parallel to the SNP-level caption below.
    # With ylim=66 and fig height=5.0", one data unit ≈ 5.45 pt, so a
    # fontsize-7 text spans ~1.28 data units, fontsize-8 ~1.47, fontsize-9
    # ~1.65. The per-block z-labels anchor at y=block_y+block_h+1.5=55.5
    # with va='bottom', so their text top is at ~56.8. Placing the
    # Bernoulli formula at y=60.0 leaves ~3 data units (~16 pt) of clear
    # whitespace above the labels; the cis-window subtitle at y=63.0
    # leaves another ~3-unit gap above the formula and stays inside the
    # 66-unit ylim.
    ax.text(50, block_y + block_h + 9.0, r'cis-window: $B$ contiguous LD blocks',
            ha='center', va='center', fontsize=9, fontweight='bold')
    ax.text(50, block_y + block_h + 6.0,
            r'Block gates: $z_b\!\sim\!\mathrm{Bernoulli}(\pi_{\mathrm{block}})$',
            ha='center', va='center', fontsize=8, color='#374151')
    ax.text(2, block_y - 1.6, r'$-1\,\mathrm{Mb}\;\leftarrow$',
            ha='left', va='top', fontsize=7,
            color='#6b7280', fontstyle='italic')
    ax.text(98, block_y - 1.6, r'$\rightarrow\;+1\,\mathrm{Mb}$',
            ha='right', va='top', fontsize=7,
            color='#6b7280', fontstyle='italic')

    # ---- Tier 2: zoom into one active block, show per-SNP γ + π_j ----
    # Show four SNPs on the left (γ_1..γ_4) and three on the right
    # (γ_{k_b-2}..γ_{k_b}) with a "⋯" continuation between them, so the
    # block reads as "k_b SNPs total" (matching the supplement's per-
    # block size notation k_b = |I_b|) rather than implying exactly
    # seven, and without conflating with the cis-window total p.
    snp_y, snp_h = 30, 5
    snp_w_each = 4.0
    snp_w_box = snp_w_each - 0.4
    left_xs = [8.0, 12.0, 16.0, 20.0]   # γ_1, γ_2, γ_3, γ_4
    right_xs = [40.0, 44.0, 48.0]       # γ_{k_b-2}, γ_{k_b-1}, γ_{k_b}
    snp_xs = left_xs + right_xs
    snp_subs = ['1', '2', '3', '4', 'k_b-2', 'k_b-1', 'k_b']
    gamma_active = [0, 0, 1, 0, 0, 1, 0]
    # Same-tone family as the block tier above (warm reds).
    ACTIVE_SNP = '#f39b7f'   # NPG salmon — same warm family as the block red
    INACTIVE_SNP = '#cbd5e1'
    ACTIVE_SNP_LABEL = '#cc6c52'
    INACTIVE_SNP_LABEL = '#94a3b8'
    # pad=0.15 prevents the rounded-box halo from overlapping adjacent
    # SNPs (the default pad=0.6 was extending each box ~0.6 units beyond
    # its nominal width, causing visible overlap at 4.0-unit spacing).
    for x, sub, g_on in zip(snp_xs, snp_subs, gamma_active):
        c = ACTIVE_SNP if g_on else INACTIVE_SNP
        box(x, snp_y, snp_w_box, snp_h, '', color=c, edgecolor='#475569',
            fontsize=6, pad=0.15)
        ax.text(x + snp_w_each/2 - 0.2, snp_y + snp_h + 0.7,
                f'$\\pi_{{{sub}}}$',
                ha='center', va='bottom', fontsize=5.5, color='#475569')
        ax.text(x + snp_w_each/2 - 0.2, snp_y - 0.8, f'$\\gamma_{{{sub}}}$',
                ha='center', va='top', fontsize=6,
                color=ACTIVE_SNP_LABEL if g_on else INACTIVE_SNP_LABEL)
    # "⋯" marker between left and right SNP groups, reading as "and many
    # more SNPs in this block".
    ax.text(32, snp_y + snp_h/2, r'$\cdots$',
            ha='center', va='center', fontsize=10, color='#6b7280')
    # Connect z_3 (the leftmost active block at x=28..40) down to the
    # centre of the SNP zoom (x≈30).
    arrow(34, block_y, 30, snp_y + snp_h + 3, color='#374151', lw=0.6)
    ax.text(50, snp_y + snp_h + 4.5, 'Per-SNP gates within active blocks: '
            r'$\gamma_j\!\sim\!\mathrm{Bernoulli}(\pi_j)$',
            ha='center', va='bottom', fontsize=8.5, fontweight='bold')

    # ---- Tier 3 (bottom-left): TSS-aware sigmoid prior ----
    # Layout note: the TSS-prior box spans y=7..23 (height 16). To keep the
    # curve and equation comfortably inside, we place the title at y=21.5,
    # the equation just below it at y=19.0, the curve in y=11.5..17.5
    # (inset_y0=11.5, inset_h=6), and the curve's x-axis label at y=10.3.
    # That leaves ≥3 units of empty space above the box bottom at y=7.
    box(4, 7, 36, 16, '', color='#e6f6f2', edgecolor='#00a087', fontsize=8)
    ax.text(22, 21.5, r'TSS-distance prior', ha='center', va='center',
            fontsize=9, fontweight='bold', color='#00a087')
    ax.text(22, 19.0, r'$\pi_j=\sigma(\alpha+\kappa\,a_j)$',
            ha='center', va='center', fontsize=8, color='#00a087')
    # Sketch curve: π_j = σ(α + κ a_j) with α=4, κ=-8 chosen so the
    # inflection sits at a_j = 0.5 Mb (the centre of the displayed window)
    # and the curve spans nearly the full [0, 1] range — so a real
    # y-axis with 0/0.5/1 tick marks reads meaningfully. Numeric values
    # are illustrative; the model fits (α, κ) per gene from data.
    import numpy as _np
    inset_x0, inset_y0, inset_w, inset_h = 8, 11.5, 28, 6
    xs = _np.linspace(0, 1, 80)
    ys = 1 / (1 + _np.exp(-(4.0 - 8.0 * xs)))   # σ(α + κ·a_j)
    xs_pix = inset_x0 + xs * inset_w
    ys_pix = inset_y0 + ys * inset_h            # direct mapping; no rescaling
    # Axes lines
    ax.plot([inset_x0, inset_x0 + inset_w], [inset_y0, inset_y0],
            color='#00a087', lw=0.6)            # x-axis
    ax.plot([inset_x0, inset_x0], [inset_y0, inset_y0 + inset_h],
            color='#00a087', lw=0.6)            # y-axis
    # Y-axis ticks at π_j = 0, 0.5, 1
    for yv in (0.0, 0.5, 1.0):
        y = inset_y0 + yv * inset_h
        ax.plot([inset_x0 - 0.3, inset_x0], [y, y], color='#00a087', lw=0.5)
        ax.text(inset_x0 - 0.5, y, f'{yv:g}', ha='right', va='center',
                fontsize=5.5, color='#00a087')
    # X-axis ticks at a_j = 0, 0.5, 1 Mb
    for xv in (0.0, 0.5, 1.0):
        x = inset_x0 + xv * inset_w
        ax.plot([x, x], [inset_y0 - 0.3, inset_y0], color='#00a087', lw=0.5)
        ax.text(x, inset_y0 - 0.5, f'{xv:g}', ha='center', va='top',
                fontsize=5.5, color='#00a087')
    # The curve itself, drawn on top of the axes
    ax.plot(xs_pix, ys_pix, color='#00a087', lw=1.2)
    # Axis labels
    ax.text(inset_x0 + inset_w/2, inset_y0 - 1.8, r'$a_j$ (Mb)',
            ha='center', va='top', fontsize=7, color='#00a087')
    ax.text(inset_x0 - 2.2, inset_y0 + inset_h/2, r'$\pi_j$',
            ha='right', va='center', fontsize=7, color='#00a087')

    # ---- Tier 3 (bottom-right): generative outcome ----
    box(50, 7, 46, 16, '', color='#f1f5f9', edgecolor='#475569', fontsize=8)
    ax.text(73, 21, 'Generative outcome', ha='center', va='center',
            fontsize=9, fontweight='bold')
    ax.text(73, 16, r'$\mathbf{y} = \mathbf{X}\boldsymbol{\beta}\;+\;'
            r'\mathbf{g}\;+\;\boldsymbol{\varepsilon}$',
            ha='center', va='center', fontsize=11)
    ax.text(73, 12, r'$\beta_j\!\sim\!z_{b(j)}\gamma_j\,'
            r'\mathcal{N}(0,\sigma_\varepsilon^{2}\eta_\beta),\;'
            r'\mathbf{g}\!\sim\!\mathcal{N}(0,\sigma_\varepsilon^{2}\eta_g\mathbf{K}),\;'
            r'\boldsymbol{\varepsilon}\!\sim\!\mathcal{N}(0,\sigma_\varepsilon^{2}\mathbf{I}_n)$',
            ha='center', va='center', fontsize=7)
    ax.text(73, 8.5, r'$\mathbf{K} = p^{-1}\,\mathbf{X}\mathbf{X}^\top$',
            ha='center', va='center', fontsize=7, color='#475569')

    # ---- Connecting arrows: top→middle→bottom (from centre of SNP zoom
    # at x≈30 down to the two lower-tier boxes). ----
    arrow(30, snp_y - 2, 22, 23, color='#00a087', lw=0.6)
    arrow(30, snp_y - 2, 73, 23, color='#475569', lw=0.6)

    out = os.path.join(OUT_DIR, 'Fig_01_architecture.pdf')
    fig.savefig(out)
    plt.close(fig)
    print(f'  fig1 → {out}')


# =============================================================================
# Figure 6 — panel benchmark: yield bars + mean test r per method
# =============================================================================
def fig6_panel_benchmark():
    """Yield + mean test r grouped bar plot from panel_long.csv."""
    p = os.path.join(ANALYSIS_PANEL_DIR, 'panel_long.csv')
    if not os.path.exists(p):
        print(f'  fig6: skip (no {p})'); return
    df = pd.read_csv(p)
    methods = ['BSLMM', 'LASSO', 'BLUP', 'TIGAR_EN', 'TIGAR_DPR', 'bsBSLMM']
    chrs = sorted(df.chrom.unique())

    # Yield (cv-r²>={CV_THRESHOLD}, plus optional test_r>{TEST_R_THRESHOLD}).
    # Apply the gate per-method because TIGAR's cv_r column is already r²
    # (CVR2 from TIGAR's own GeneInfo file) while every other method's column
    # is raw r.
    def _pass_subdf(sub, name):
        if str(name).startswith('TIGAR'):
            cv_pass = sub.cv_r >= CV_THRESHOLD
        else:
            cv_pass = (sub.cv_r ** 2) >= CV_THRESHOLD
        if TEST_R_THRESHOLD is not None:
            cv_pass = cv_pass & sub.test_r.notna() & (sub.test_r > TEST_R_THRESHOLD)
        return int(cv_pass.sum())
    yld = pd.DataFrame({m: [_pass_subdf(df[(df.method == m) & (df.chrom == c)], m)
                            for c in chrs]
                        for m in methods}, index=chrs)
    yld.loc['TOTAL'] = yld.sum()

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_DOUBLE, 3.0),
                             constrained_layout=True)

    # Left: yield bars
    ax = axes[0]
    x = np.arange(len(chrs))
    w = 0.13
    for i, m in enumerate(methods):
        ax.bar(x + (i - 2.5) * w, yld.loc[chrs, m].values, w,
               label=disp(m), color=color(m))
    ax.set_xticks(x); ax.set_xticklabels([str(c) for c in chrs])
    ax.set_xlabel('Chromosome')
    yld_gate = (f'cv-r² ≥ {CV_THRESHOLD} ∩ test-r > {TEST_R_THRESHOLD}'
                if TEST_R_THRESHOLD is not None else
                f'cv-r² ≥ {CV_THRESHOLD}')
    ax.set_ylabel(f'Genes ({yld_gate})')
    ax.legend(ncol=2, loc='upper right', fontsize=6)
    ax.grid(axis='y', alpha=0.3, lw=0.4)
    panel_label(ax, 'A')

    # Right: mean test_r among CV-passing.
    # bsBSLMM/BSLMM/LASSO/BLUP store raw r → gate cv_r²≥{CV_THRESHOLD};
    # TIGAR stores r² (CVR2) already → gate cv_r≥{CV_THRESHOLD} directly.
    # Squaring TIGAR's already-squared cv_r before gating would discard the
    # bottom 75 % of TIGAR genes and inflate the bar (the bug that produced
    # 0.580 for TIGAR EN before this fix).
    means = []
    for m in methods:
        method_df = df[df.method == m]
        if str(m).startswith('TIGAR'):
            cv_pass = method_df.cv_r >= CV_THRESHOLD
        else:
            cv_pass = method_df.cv_r ** 2 >= CV_THRESHOLD
        if TEST_R_THRESHOLD is not None:
            cv_pass = cv_pass & method_df.test_r.notna() & (method_df.test_r > TEST_R_THRESHOLD)
        means.append(float(method_df.loc[cv_pass, 'test_r'].mean()))
    ax = axes[1]
    bars = ax.bar([disp(m) for m in methods], means,
                  color=[color(m) for m in methods])
    gate_label = (f'cv-r² ≥ {CV_THRESHOLD} ∩ test_r > {TEST_R_THRESHOLD}'
                  if TEST_R_THRESHOLD is not None else
                  f'cv-r² ≥ {CV_THRESHOLD}')
    ax.set_ylabel(f'Mean test r ({gate_label})')
    ax.tick_params(axis='x', rotation=20)
    ax.grid(axis='y', alpha=0.3, lw=0.4)
    for b, v in zip(bars, means):
        ax.text(b.get_x() + b.get_width()/2, v + 0.005, f'{v:.3f}',
                ha='center', fontsize=6)
    panel_label(ax, 'B')

    out = os.path.join(OUT_DIR, 'Fig_02_panel_benchmark.pdf')
    fig.savefig(out)
    plt.close(fig)
    print(f'  fig6 → {out}')


# =============================================================================
# Figure 7 — genome-wide chromosome-level yield (22 autosomes)
# =============================================================================
def fig07_genomewide_yield():
    """Stacked grouped-bar yield chart for all 22 autosomes.

    Mirrors Fig 6 panel A but extended to every chromosome bsBSLMM was fit
    on. Reads ablation_long.csv (which carries cv_r columns for BSLMM,
    bsBSLMM block-only, bsBSLMM, TIGAR EN, TIGAR DPR across all 22 chrs).
    """
    p = os.path.join(ANALYSIS_ABLATION_DIR, 'ablation_long.csv')
    if not os.path.exists(p):
        print(f'  fig7: skip (no {p})'); return
    df = pd.read_csv(p)
    methods = [
        ('bslmm',                'BSLMM'),
        ('bsbslmm_block_only',   'bsBSLMM (block-only)'),
        ('bsbslmm',              'bsBSLMM'),
        ('tigar_en',             'TIGAR EN'),
        ('tigar_dpr',            'TIGAR DPR'),
    ]
    chrs = sorted(df.chrom.unique())

    # Yield gate is uniformly cv_r² ≥ {CV_THRESHOLD} for every method here:
    # ablation_compare.py applies np.sqrt() to TIGAR's CVR2 column when it
    # writes ablation_long.csv, so all five tigar/non-tigar columns hold
    # raw Pearson r. (panel_long.csv keeps TIGAR's r² verbatim — different
    # convention; that's why fig6 has a per-method gate but fig7 doesn't.)
    # If TEST_R_THRESHOLD is set, also require test_r > T per-method.
    def _pass(sub, code):
        cv_col = f'{code}_cv_r'; t_col = f'{code}_test_r'
        s = sub[[cv_col, t_col]].dropna(subset=[cv_col])
        cv_pass = (s[cv_col] ** 2) >= CV_THRESHOLD
        if TEST_R_THRESHOLD is not None:
            cv_pass = cv_pass & s[t_col].notna() & (s[t_col] > TEST_R_THRESHOLD)
        return int(cv_pass.sum())

    yld = pd.DataFrame(
        {label: [_pass(df[df.chrom == c], code)
                 for c in chrs]
         for code, label in methods}, index=chrs)

    fig, ax = plt.subplots(figsize=(WIDTH_DOUBLE, 3.2),
                           constrained_layout=True)
    x = np.arange(len(chrs))
    w = 0.16
    for i, (code, label) in enumerate(methods):
        ax.bar(x + (i - 2) * w, yld[label].values, w,
               label=label, color=color(code))
    ax.set_xticks(x); ax.set_xticklabels([str(c) for c in chrs])
    ax.set_xlabel('Chromosome')
    gate_label = (f'cv-r² ≥ {CV_THRESHOLD} ∩ test_r > {TEST_R_THRESHOLD}'
                  if TEST_R_THRESHOLD is not None else
                  f'cv-r² ≥ {CV_THRESHOLD}')
    ax.set_ylabel(f'Genes with {gate_label}')
    ax.legend(ncol=5, loc='upper center', fontsize=6,
              bbox_to_anchor=(0.5, 1.10), frameon=False)
    ax.grid(axis='y', alpha=0.3, lw=0.4)

    out = os.path.join(OUT_DIR, 'Fig_S1_genomewide.pdf')
    fig.savefig(out)
    plt.close(fig)
    print(f'  fig7 → {out}')


# =============================================================================
# Figure 9 — stratified H2H Δ test r (mirrors stratified_h2h.py)
# =============================================================================
def fig9_stratified_h2h():
    """Three-panel stratified H2H Δ test_r vs tertile of {within-block LD,
    #cis-SNPs, #LD blocks} on the bsBSLMM ∩ BSLMM panel CV-passing intersection.

    Computes the same tertile cuts as scripts/stratified_h2h.py so the
    figure cannot drift from the §3.6.4 table.
    """
    p = os.path.join(ANALYSIS_PANEL_DIR, 'panel_long.csv')
    if not os.path.exists(p):
        print(f'  fig9: skip (no {p})'); return
    panel = pd.read_csv(p)
    bs = panel[panel.method == 'bsBSLMM'].rename(
        columns={'cv_r': 'bsbslmm_cv_r', 'test_r': 'bsbslmm_test_r'})
    bl = panel[panel.method == 'BSLMM'].rename(
        columns={'cv_r': 'bslmm_cv_r', 'test_r': 'bslmm_test_r'})
    m = bs[['gene_id', 'bsbslmm_cv_r', 'bsbslmm_test_r']].merge(
        bl[['gene_id', 'bslmm_cv_r', 'bslmm_test_r']], on='gene_id', how='outer')

    # Per-gene metadata: pull p, n_blocks, mean_within_block_ld from gene_info.json
    rows = []
    for c in range(1, 23):
        for f in glob.glob(str(gene_data_dir(c) / '*' / 'gene_info.json')):
            try:
                d = _json.load(open(f))
                rows.append({'gene_id': d['gene_id'], 'chrom': c,
                             'p': d.get('p'), 'n_blocks': d.get('n_blocks'),
                             'mean_within_block_ld': d.get('mean_within_block_ld')})
            except Exception:
                pass
    meta = pd.DataFrame(rows)
    m = m.merge(meta, on='gene_id', how='left').dropna(
        subset=['p', 'n_blocks', 'mean_within_block_ld'])
    m['both_pass'] = (m.bsbslmm_cv_r ** 2 >= CV_THRESHOLD) & (m.bslmm_cv_r ** 2 >= CV_THRESHOLD) \
                     & m.bsbslmm_test_r.notna() & m.bslmm_test_r.notna()
    if TEST_R_THRESHOLD is not None:
        m['both_pass'] = m['both_pass'] & (m.bsbslmm_test_r > TEST_R_THRESHOLD) \
                                        & (m.bslmm_test_r > TEST_R_THRESHOLD)
    shared = m[m.both_pass].copy()
    shared['delta'] = shared.bsbslmm_test_r - shared.bslmm_test_r

    panels = [
        ('mean_within_block_ld', r'Within-block LD ($|r|$)'),
        ('p',                    'Number of cis-SNPs (p)'),
        ('n_blocks',             'Number of LD blocks'),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH_DOUBLE, 2.8),
                             constrained_layout=True, sharey=True)
    def _fmt(v):
        """Compact numeric formatter — avoids scientific notation for
        integer counts, keeps two sigfigs for small floats."""
        if abs(v) >= 100:
            return f'{v:.0f}'
        if abs(v) >= 10:
            return f'{v:.1f}'
        return f'{v:.2g}'

    for ax, (var, label) in zip(axes, panels):
        q1, q2 = shared[var].quantile([1/3, 2/3])
        bins = [-np.inf, q1, q2, np.inf]
        tick_labs = ['T1', 'T2', 'T3']
        shared['_strat'] = pd.cut(shared[var], bins=bins, labels=tick_labs)
        gb = shared.groupby('_strat', observed=True)['delta']
        means  = gb.mean().reindex(tick_labs).values
        ns     = gb.size().reindex(tick_labs).values
        ax.bar(np.arange(3), means, color=color('bsBSLMM'),
               edgecolor='none', alpha=0.88, width=0.62)
        ax.axhline(0, color='black', lw=0.5)
        for i, (mn, n) in enumerate(zip(means, ns)):
            ax.text(i, mn + (0.0009 if mn >= 0 else -0.0015),
                    f'{mn:+.3f}', ha='center',
                    va='bottom' if mn >= 0 else 'top', fontsize=6.5)
            ax.text(i, 0.025, f'n={n}', ha='center', va='bottom',
                    fontsize=5.8, color='#4b5563',
                    transform=ax.get_xaxis_transform())
        ax.set_xticks(range(3)); ax.set_xticklabels(tick_labs, fontsize=7)
        # Tertile cut values stacked on their own lines so they never
        # clip the panel-width or bleed into the neighbour subplot.
        ax.set_xlabel(
            f'{label}\n'
            f'T1 ≤ {_fmt(q1)}\n'
            f'T2 ∈ ({_fmt(q1)}, {_fmt(q2)}]\n'
            f'T3 > {_fmt(q2)}',
            fontsize=6.5)
        if ax is axes[0]:
            ax.set_ylabel('Δ test r (bsBSLMM − BSLMM)')
        ax.grid(axis='y', alpha=0.22, lw=0.4)
        ax.set_axisbelow(True)
    panel_label(axes[0], 'A')
    panel_label(axes[1], 'B')
    panel_label(axes[2], 'C')

    out = os.path.join(OUT_DIR, 'Fig_S2_stratified_h2h.pdf')
    fig.savefig(out)
    plt.close(fig)
    print(f'  fig9 → {out}  (n_shared={len(shared)})')


# =============================================================================
# Figure 11 — ablation: yield + stratified H2H decomposition
# =============================================================================
def fig11_ablation():
    p = os.path.join(ANALYSIS_ABLATION_DIR, 'ablation_long.csv')
    if not os.path.exists(p):
        print(f'  fig11: skip (no {p})'); return
    df = pd.read_csv(p)

    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_DOUBLE, 3.2),
                             constrained_layout=True,
                             gridspec_kw={'wspace': 0.25})

    # Panel A — yield by method per chromosome
    ax = axes[0]
    chrs = sorted(df.chrom.unique())
    x = np.arange(len(chrs))
    w = 0.25

    def _yield_for(sub, code):
        cv_col = f'{code}_cv_r'; t_col = f'{code}_test_r'
        cv_pass = (sub[cv_col] ** 2) >= CV_THRESHOLD
        if TEST_R_THRESHOLD is not None:
            cv_pass = cv_pass & sub[t_col].notna() & (sub[t_col] > TEST_R_THRESHOLD)
        return int(cv_pass.sum())

    bs_y          = [_yield_for(df[df.chrom == c], 'bslmm')              for c in chrs]
    bsbslmm_bo_y  = [_yield_for(df[df.chrom == c], 'bsbslmm_block_only') for c in chrs]
    bsbslmm_y     = [_yield_for(df[df.chrom == c], 'bsbslmm')            for c in chrs]
    ax.bar(x - w, bs_y, w, label='BSLMM', color=color('BSLMM'))
    ax.bar(x, bsbslmm_bo_y, w, label='bsBSLMM (block-only)', color=color('bsBSLMM_block_only'))
    ax.bar(x + w, bsbslmm_y, w, label='bsBSLMM', color=color('bsBSLMM'))
    ax.set_xticks(x); ax.set_xticklabels([str(c) for c in chrs])
    ax.set_xlabel('Chromosome')
    gate_label = (f'cv-r² ≥ {CV_THRESHOLD} ∩ test_r > {TEST_R_THRESHOLD}'
                  if TEST_R_THRESHOLD is not None else
                  f'cv-r² ≥ {CV_THRESHOLD}')
    ax.set_ylabel(f'Genes with {gate_label}')
    ax.legend(loc='upper right', fontsize=6)
    ax.grid(axis='y', alpha=0.3, lw=0.4)
    panel_label(ax, 'A')

    # Panel B — stratified H2H Δ test_r (aggregated across chrs)
    ax = axes[1]
    pairs = [
        ('+block',    'bsbslmm_block_only_test_r', 'bslmm_test_r', 'bsbslmm_block_only_cv_r', 'bslmm_cv_r'),
        ('+TSS',      'bsbslmm_test_r', 'bsbslmm_block_only_test_r',   'bsbslmm_cv_r', 'bsbslmm_block_only_cv_r'),
        ('combined',  'bsbslmm_test_r', 'bslmm_test_r', 'bsbslmm_cv_r', 'bslmm_cv_r'),
    ]
    means_both = []; means_yield = []; ns_both = []; ns_yield = []
    for label, a_t, b_t, a_cv, b_cv in pairs:
        sub = df.dropna(subset=[a_t, b_t])
        a_pass = (sub[a_cv] ** 2) >= CV_THRESHOLD
        b_pass = (sub[b_cv] ** 2) >= CV_THRESHOLD
        if TEST_R_THRESHOLD is not None:
            a_pass = a_pass & sub[a_t].notna() & (sub[a_t] > TEST_R_THRESHOLD)
            b_pass = b_pass & sub[b_t].notna() & (sub[b_t] > TEST_R_THRESHOLD)
        both = a_pass & b_pass
        new_only = a_pass & ~b_pass
        means_both.append(float((sub.loc[both, a_t] - sub.loc[both, b_t]).mean()))
        means_yield.append(float(sub.loc[new_only, a_t].mean()))
        ns_both.append(int(both.sum()))
        ns_yield.append(int(new_only.sum()))
    xpos = np.arange(len(pairs))
    ax.bar(xpos - 0.2, means_both,  0.4, label='Δ test r on shared CV-pass',
           color=color('bsBSLMM_block_only'))
    ax.bar(xpos + 0.2, means_yield, 0.4, label='test r on yield-only',
           color=color('bsBSLMM'))
    ax.set_xticks(xpos); ax.set_xticklabels([p[0] for p in pairs])
    ax.set_xlabel('Ablation step')
    ax.axhline(0, color='black', lw=0.5)
    ax.set_ylabel('Test r (gain or absolute)')
    # Legend above the axes so it never sits on top of bars
    ax.legend(loc='upper center', ncol=2, fontsize=6,
              bbox_to_anchor=(0.5, 1.12), frameon=False)
    ax.grid(axis='y', alpha=0.3, lw=0.4)
    for i, (n_b, n_y) in enumerate(zip(ns_both, ns_yield)):
        ax.text(i - 0.2, max(means_both[i] + 0.005, 0.005), f'n={n_b}',
                ha='center', fontsize=5.5)
        ax.text(i + 0.2, max(means_yield[i] + 0.005, 0.005), f'n={n_y}',
                ha='center', fontsize=5.5)
    panel_label(ax, 'B')

    out = os.path.join(OUT_DIR, 'Fig_S4_ablation.pdf')
    fig.savefig(out)
    plt.close(fig)
    print(f'  fig08 (ablation) → {out}')


# =============================================================================
# Figure 12/13 — speed: cost-quality frontier + scaling exponent
# =============================================================================
def _panel_quality_table():
    """OVERALL panel mean test r among CV-passing genes per method.

    Aligned with Table 7 in the manuscript: averaged across all panel
    chromosomes in panel_long.csv (bsBSLMM/BSLMM/LASSO/BLUP/TIGAR_EN/
    TIGAR_DPR) and ablation_long.csv (bsBSLMM block-only).  No values are
    hard-coded — re-running panel_compare or ablation_compare propagates
    here automatically.

    Cost-quality framing follows §3.8 of the manuscript: x-axis (wall
    time) is measured on chr20; y-axis (quality) is the OVERALL panel
    mean test r among CV-passing genes.
    """
    qual = {}
    panel_p = os.path.join(ANALYSIS_PANEL_DIR, 'panel_long.csv')
    if os.path.exists(panel_p):
        pl = pd.read_csv(panel_p)
        for m in pl.method.unique():
            sub = pl[pl.method == m]
            # bsBSLMM/BSLMM/LASSO/BLUP store raw r → gate on r²≥{CV_THRESHOLD}.
            # TIGAR stores r² already (CVR2 column) → gate directly.
            cv_pass = (sub.cv_r ** 2 >= CV_THRESHOLD) if not str(m).startswith('TIGAR') \
                       else (sub.cv_r >= CV_THRESHOLD)
            v = sub.loc[cv_pass & sub.test_r.notna(), 'test_r']
            if len(v):
                qual[disp(m)] = float(v.mean())
    abl_p = os.path.join(ANALYSIS_ABLATION_DIR, 'ablation_long.csv')
    if os.path.exists(abl_p):
        al = pd.read_csv(abl_p)
        al = al.dropna(
            subset=['bsbslmm_block_only_cv_r', 'bsbslmm_block_only_test_r'])
        cv_pass = al.bsbslmm_block_only_cv_r ** 2 >= CV_THRESHOLD
        if cv_pass.sum() > 0:
            qual['bsBSLMM (block-only)'] = float(
                al.loc[cv_pass, 'bsbslmm_block_only_test_r'].mean())
    return qual


def _panel_yield_table():
    """OVERALL count of genes passing both prediction filters per method.

    Each method passes a gene when cv_r²>=CV_THRESHOLD AND test_r>TEST_R_THRESHOLD.
    Because each method's CV-pass set has different size, the pass-both-filters
    count is a sample-size-free measure of how many usable
    predictors a method delivers across the panel — matching the headline
    retention metric in §3.1 and Table 1, and avoiding the survivor-bias
    artefact of averaging test r over each method's own CV-pass set.
    """
    yld = {}
    panel_p = os.path.join(ANALYSIS_PANEL_DIR, 'panel_long.csv')
    if os.path.exists(panel_p):
        pl = pd.read_csv(panel_p)
        for m in pl.method.unique():
            sub = pl[pl.method == m]
            if str(m).startswith('TIGAR'):
                cv_pass = sub.cv_r >= CV_THRESHOLD
            else:
                cv_pass = sub.cv_r ** 2 >= CV_THRESHOLD
            if TEST_R_THRESHOLD is not None:
                cv_pass = cv_pass & sub.test_r.notna() & (sub.test_r > TEST_R_THRESHOLD)
            yld[disp(m)] = int(cv_pass.sum())
    abl_p = os.path.join(ANALYSIS_ABLATION_DIR, 'ablation_long.csv')
    if os.path.exists(abl_p):
        al = pd.read_csv(abl_p)
        al = al.dropna(
            subset=['bsbslmm_block_only_cv_r', 'bsbslmm_block_only_test_r'])
        cv_pass = al.bsbslmm_block_only_cv_r ** 2 >= CV_THRESHOLD
        if TEST_R_THRESHOLD is not None:
            cv_pass = cv_pass & (al.bsbslmm_block_only_test_r > TEST_R_THRESHOLD)
        yld['bsBSLMM (block-only)'] = int(cv_pass.sum())
    return yld


def fig12_13_speed():
    p = 'results/benchmark_G/analysis_speed/speed_chr20.csv'
    if not os.path.exists(p):
        print(f'  fig12/13: skip (no {p})'); return
    df = pd.read_csv(p)
    # Quality y-axis = count of genes passing both prediction filters
    # (Table 1 headline
    # metric). Mean test r among each method's own CV-pass set was the
    # earlier choice but it has a survivor-bias artefact: LASSO retains
    # only 8.4k CV-pass genes vs bsBSLMM's 12.2k, so its mean r is
    # averaged over a smaller, easier subset and looks artificially high.
    # The pass-both-filters count is sample-size-free and matches the manuscript's
    # headline retention claim in §3.1.
    method_y = _panel_yield_table()

    # Figure S6 — runtime: cost-yield frontier + scaling.
    # Wall times split into two natural clusters: BLUP alone at ≈11 ms,
    # and LASSO/BSLMM/bsBSLMM/bsBSLMM (block-only)/bsBSLMM (C++) at
    # ≈14-56 s. A log x-axis previously compressed the slow cluster into
    # a narrow band where bsBSLMM (C++) overlapped BSLMM. A broken linear
    # x-axis dedicates one short panel to BLUP and a wider panel to the
    # MCMC/penalised methods so the per-method spread is readable.
    from matplotlib.gridspec import GridSpec
    fig = plt.figure(figsize=(WIDTH_DOUBLE, 3.35), constrained_layout=False)
    outer = GridSpec(1, 2, figure=fig, width_ratios=[1.05, 1.0], wspace=0.32)
    gs_cost = outer[0].subgridspec(1, 2, width_ratios=[1, 4], wspace=0.06)
    ax_l = fig.add_subplot(gs_cost[0])
    ax_r = fig.add_subplot(gs_cost[1], sharey=ax_l)
    XLIM_L = (0.0, 0.02)    # covers BLUP (~0.011 s after the timer fix
                            # that includes GRM + eigendecomp overhead)
    XLIM_R = (10.0, 65.0)   # covers LASSO 14 → bsBSLMM Numba 55.6
    # Plot baselines first, then the bsBSLMM family on top, so the
    # focal-method markers are not occluded by a near-overlapping
    # baseline. Colour distinguishes variants (bsBSLMM C++ uses NPG
    # muted-purple #a15d84; bsBSLMM red; BSLMM cyan).
    baselines = sorted(m for m in df.method.unique()
                        if not m.startswith(('bsbslmm', 'bsBSLMM')))
    bsbslmm_family = sorted(m for m in df.method.unique()
                             if m.startswith(('bsbslmm', 'bsBSLMM')))
    methods_seen = baselines + bsbslmm_family
    # Per-method label offsets (points) to dodge collisions in the bsBSLMM
    # cluster (block-only / Numba / C++ all sit near the same quality).
    label_dxdy = {
        'bsbslmm':            (4, 8),
        'bsbslmm_block_only': (-12, -10),
        'bsbslmm_native':     (-6, -12),
        'bslmm':              (4, -10),
        'lasso':              (4, 4),
        'blup':               (4, 4),
    }
    for m in methods_seen:
        wall = df[df.method == m].fit_time_s.median()
        q = method_y.get(disp(m), float('nan'))
        # bsbslmm_native produces the same posterior as bsbslmm (verified
        # bit-equivalent); inherit the same yield datapoint.
        if (q != q) and m in ('bsbslmm_native', 'bsBSLMM_native'):
            q = method_y.get('bsBSLMM', float('nan'))
        z = 4 if m in bsbslmm_family else 3
        c = color(m)
        # Route each point to whichever panel its wall time falls into.
        target = ax_l if wall <= XLIM_L[1] else ax_r
        target.scatter(wall, q, s=40, color=c, edgecolors='black',
                       lw=0.5, zorder=z)
        dx, dy = label_dxdy.get(m, (4, 4))
        ha = 'right' if dx < 0 else 'left'
        target.annotate(disp(m), (wall, q), xytext=(dx, dy),
                        textcoords='offset points', fontsize=6, ha=ha)
    ax_l.set_xlim(*XLIM_L); ax_r.set_xlim(*XLIM_R)
    # Add headroom above the top marker so labels (and the bsBSLMM (C++)
    # callout in particular) sit clear of the broken-axis diagonal at the
    # top of the panel. Data range is ~2,194 (BLUP) to ~3,518 (bsBSLMM).
    ax_l.set_ylim(2050, 3700)
    # Hide inner spines and redundant y-tick labels on the right panel.
    ax_l.spines['right'].set_visible(False)
    ax_r.spines['left'].set_visible(False)
    ax_r.tick_params(axis='y', which='both', left=False, labelleft=False)
    # Tick formatting per-panel: left panel needs only a couple of ticks
    # for clarity (BLUP is the lone occupant).
    ax_l.set_xticks([0.0, 0.01])
    ax_l.set_xticklabels(['0', '0.01'], fontsize=6)
    # Diagonal break marks at the inner edges.
    d = 0.015
    bk = dict(color='k', lw=0.6, clip_on=False)
    ax_l.plot([1 - d, 1 + d], [-d, +d], transform=ax_l.transAxes, **bk)
    ax_l.plot([1 - d, 1 + d], [1 - d, 1 + d],
              transform=ax_l.transAxes, **bk)
    ax_r.plot([-d, +d], [-d, +d], transform=ax_r.transAxes, **bk)
    ax_r.plot([-d, +d], [1 - d, 1 + d], transform=ax_r.transAxes, **bk)
    ax_r.set_xlabel('Median full-fit wall (s)')
    ax_r.set_title('Cost-yield frontier', fontsize=8)
    ax_l.set_ylabel(
        f'Genes passing both filters (cv-r² ≥ {CV_THRESHOLD} and test r > {TEST_R_THRESHOLD})')
    for ax in (ax_l, ax_r):
        ax.grid(alpha=0.3, lw=0.4)
    panel_label(ax_l, 'A')

    # Panel B — scaling: wall vs p (cis-SNPs).
    # Data source: speed_scaling.csv — a separate run on 20 genes picked
    # log-uniformly across the genome-wide p range (p ≈ 74 to 30,012,
    # ~2.6 log10-decades), so the fitted slope is interpretable as an
    # empirical scaling exponent rather than a noise line over a narrow
    # p band. The previous version used the same 10 chr20 genes as the
    # cost-quality panel (p ≈ 4200-7700, <0.3 log10-decades), which made
    # LASSO's fit visually misleading.
    scaling_csv = 'results/benchmark_G/analysis_speed/speed_scaling.csv'
    df_scale = pd.read_csv(scaling_csv) if os.path.exists(scaling_csv) else df
    # Use a broken y-axis: BLUP sits around 0.01 s while all other methods
    # sit around 10-60 s. A single log y-axis technically shows both, but
    # spends most of its vertical range on empty space and makes the slow
    # methods hard to compare. The two bands preserve the BLUP baseline
    # while expanding the LASSO/MCMC region.
    gs_scale = outer[1].subgridspec(2, 1, height_ratios=[4, 1], hspace=0.06)
    ax_hi = fig.add_subplot(gs_scale[0])
    ax_lo = fig.add_subplot(gs_scale[1], sharex=ax_hi)
    YLIM_HI = (0.05, 500.0)   # covers LASSO 0.075 → bsBSLMM 363
    YLIM_LO = (0.003, 0.04)   # covers BLUP 0.0055 → 0.028
    for m in methods_seen:
        sub = df_scale[df_scale.method == m].groupby('gene_id').agg(
            wall=('fit_time_s', 'median'), p=('p', 'first'))
        if len(sub) < 3:
            continue
        x = np.log10(sub.p.values)
        y = np.log10(np.maximum(sub.wall.values, 1e-3))
        wall = sub.wall.values
        target = ax_lo if np.nanmedian(wall) < 1.0 else ax_hi
        target.scatter(sub.p.values, wall, s=7, alpha=0.55,
                       label=disp(m), color=color(m), edgecolors='none')
        slope, intercept = np.polyfit(x, y, 1)
        xs = np.array([sub.p.min(), sub.p.max()])
        target.plot(xs, 10 ** (slope * np.log10(xs) + intercept), '-',
                    lw=0.9, color=color(m))
    for ax in (ax_hi, ax_lo):
        ax.set_xscale('log')
        ax.set_yscale('log')
        ax.grid(which='both', alpha=0.3, lw=0.4)
    ax_hi.set_ylim(*YLIM_HI)
    ax_lo.set_ylim(*YLIM_LO)
    ax_hi.tick_params(axis='x', which='both', labelbottom=False)
    ax_hi.spines['bottom'].set_visible(False)
    ax_lo.spines['top'].set_visible(False)
    ax_lo.set_xlabel('p (cis-SNPs)')
    ax_hi.set_ylabel('Full-fit wall (s)')
    ax_hi.set_title('Scaling with cis-window size', fontsize=8)
    # Diagonal break marks.
    d = 0.015
    bk = dict(color='k', lw=0.6, clip_on=False)
    ax_hi.plot([-d, +d], [-d, +d], transform=ax_hi.transAxes, **bk)
    ax_hi.plot([1 - d, 1 + d], [-d, +d], transform=ax_hi.transAxes, **bk)
    ax_lo.plot([-d, +d], [1 - d, 1 + d], transform=ax_lo.transAxes, **bk)
    ax_lo.plot([1 - d, 1 + d], [1 - d, 1 + d],
               transform=ax_lo.transAxes, **bk)
    # One legend for both bands, with labels ordered by plotting order.
    handles, labels = [], []
    for ax in (ax_hi, ax_lo):
        h, lab = ax.get_legend_handles_labels()
        handles.extend(h); labels.extend(lab)
    seen = {}
    for h, lab in zip(handles, labels):
        seen.setdefault(lab, h)
    ax_hi.legend(seen.values(), seen.keys(), loc='upper left',
                 ncol=1, fontsize=5.8, frameon=False)
    panel_label(ax_hi, 'B')
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.17, top=0.88)
    out = os.path.join(OUT_DIR, 'Fig_S6_runtime.pdf')
    fig.savefig(out); plt.close(fig)
    print(f'  figS6 (runtime) → {out}')


# =============================================================================
# Figures 2/3/4 — simulation
# =============================================================================
def fig_simulation():
    p = 'results/benchmark_G/analysis_simulation/sim_long.csv'
    if not os.path.exists(p):
        print(f'  sim figs: skip (no {p})'); return
    df = pd.read_csv(p)
    if len(df) == 0:
        print(f'  sim figs: empty CSV'); return
    methods = ['lasso', 'blup', 'tigar_en', 'tigar_dpr', 'bslmm', 'bsBSLMM_block_only', 'bsBSLMM']
    methods = [m for m in methods if m in df.method.unique()]
    scenarios = sorted(df.scenario.unique())
    scenario_label = {
        'polygenic_dominant': 'Polygenic\ndominant',
        'sparse_high_snr': 'Sparse\nhigh SNR',
        'sparse_low_snr': 'Sparse\nlow SNR',
    }
    scenario_labels = [scenario_label.get(s, str(s).replace('_', ' '))
                       for s in scenarios]

    # Figure S3 — simulation prediction and coefficient recovery.
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH_DOUBLE, 3.25),
                             constrained_layout=False)
    fig.subplots_adjust(left=0.08, right=0.99, bottom=0.20, top=0.82,
                        wspace=0.30)
    x = np.arange(len(scenarios)); w = 0.85 / max(len(methods), 1)
    ax = axes[0]
    for i, m in enumerate(methods):
        means = [float(df[(df.scenario == s) & (df.method == m)].cv_r.mean())
                 for s in scenarios]
        ax.bar(x + (i - len(methods) / 2 + 0.5) * w, means, w,
               label=disp(m), color=color(m))
    ax.set_xticks(x); ax.set_xticklabels(scenario_labels)
    ax.set_xlabel('Simulation scenario')
    ax.set_ylabel('Mean 5-fold CV r')
    ax.set_title('Prediction')
    ax.grid(axis='y', alpha=0.3, lw=0.4)
    panel_label(ax, 'A')

    # β recovery (corr with truth). BLUP does not return per-SNP β in the
    # sim pipeline, so it is omitted from this panel rather than shown as NaN.
    methods_b = [m for m in methods
                 if not all(np.isnan([df[(df.scenario==s) & (df.method==m)].beta_corr.mean()
                                      for s in scenarios]))]
    w_b = 0.85 / max(len(methods_b), 1)
    ax = axes[1]
    for i, m in enumerate(methods_b):
        means = [float(df[(df.scenario==s) & (df.method==m)].beta_corr.mean()) for s in scenarios]
        ax.bar(x + (i - len(methods_b)/2 + 0.5) * w_b, means, w_b,
               label=disp(m), color=color(m))
    ax.set_xticks(x); ax.set_xticklabels(scenario_labels)
    ax.set_xlabel('Simulation scenario')
    ax.set_ylabel(r'Mean corr($\hat\beta$, $\beta_{\mathrm{true}}$)')
    ax.axhline(0, color='black', lw=0.5)
    ax.set_title('Coefficient recovery')
    ax.grid(axis='y', alpha=0.3, lw=0.4)
    panel_label(ax, 'B')

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=len(methods),
               fontsize=6, frameon=False, bbox_to_anchor=(0.5, 0.98))
    out = os.path.join(OUT_DIR, 'Fig_S3_simulation.pdf')
    fig.savefig(out); plt.close(fig)
    print(f'  figS3 → {out}')



def main():
    print(f'Writing figures to {OUT_DIR}/')
    fig01_architecture()
    fig6_panel_benchmark()
    fig07_genomewide_yield()
    fig9_stratified_h2h()
    fig11_ablation()
    fig12_13_speed()
    fig_simulation()
    print('Done.')


if __name__ == '__main__':
    main()
