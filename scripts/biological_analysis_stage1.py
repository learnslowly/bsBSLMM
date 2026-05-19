#!/usr/bin/env python3
"""Biological-insight analysis Stage 1.

Three figures for the manuscript:
  1. cis-architecture decomposition (PVE, PGE, #active blocks vs cv_r²)
  2. TSS-distance-prior validation (β_coef distribution, β vs distance, β_coef
     vs Δr-over-BSLMM)
  3. Case studies (2 mini-locuszoom panels: largest bsBSLMM win + ERAP2/IRF5)

All inputs come from existing per-gene posteriors:
  - fulldev_result.json (sigma2, sigma_a2, sigma_b2, n_active, alpha, beta_coef, ...)
  - beta.npz (beta_mean, beta_std, beta_q025, beta_q975, positions)
  - gene_info.json (gene_start)
  - panel_long.csv (per-gene per-method cv_r and test_r)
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
apply_style()

OUT_DIR = 'manuscript/figures'
ANALYSIS_DIR = 'results/benchmark_G/analysis_biology_stage1'
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(ANALYSIS_DIR, exist_ok=True)

BSBSLMM_FDEV = 'results/benchmark_G/bsbslmm_fulldev_chr{c}/chr{c}'
GENE_DATA = 'data/real_G/chr{c}/{gid}'

CV_THRESHOLD = 0.01  # matches panel_compare.py + TIGAR paper convention


# =============================================================================
# Load all bsBSLMM fulldev_result.json across 22 chrs → DataFrame
# =============================================================================
def load_bsbslmm_meta():
    rows = []
    for c in range(1, 23):
        for f in glob.glob(f'results/benchmark_G/bsbslmm_fulldev_chr{c}/chr{c}/*/fulldev_result.json'):
            try:
                d = json.load(open(f))
                if d.get('status') != 'success':
                    continue
                rows.append({
                    'gene_id': d['gene_id'], 'chrom': d['chrom'],
                    'n': d['n'], 'p': d['p'], 'n_blocks': d['n_blocks'],
                    'n_active_snps': d['n_active_snps_mean'],
                    'n_active_blocks': d['n_active_blocks_mean'],
                    'sigma2': d['sigma2_mean'],
                    'sigma_a2': d['sigma_a2_mean'],
                    'sigma_b2': d['sigma_b2_mean'],
                    'pi_block': d['pi_block_mean'],
                    'alpha': d['alpha_mean'],
                    'beta_coef': d['beta_coef_mean'],
                    'mh_accept': d.get('mh_accept_rate', float('nan')),
                })
            except Exception:
                pass
    df = pd.DataFrame(rows)
    # PVE = (n_active·σ_a² + σ_b²) / (n_active·σ_a² + σ_b² + 1)
    # PGE = n_active·σ_a² / (n_active·σ_a² + σ_b²)
    sparse_var = df.n_active_snps * df.sigma_a2
    poly_var = df.sigma_b2
    df['PVE'] = (sparse_var + poly_var) / (sparse_var + poly_var + 1.0)
    df['PGE'] = sparse_var / np.maximum(sparse_var + poly_var, 1e-9)
    df.loc[(sparse_var + poly_var) < 1e-6, 'PGE'] = float('nan')   # uninformative
    return df


# =============================================================================
# Load panel_long.csv → BSLMM and bsBSLMM per-gene CV r
# =============================================================================
def load_panel():
    p = 'results/benchmark_G/analysis_panel/panel_long.csv'
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    bsbslmm = df[df.method == 'bsBSLMM'][['gene_id','chrom','cv_r','test_r']].rename(
        columns={'cv_r': 'bsbslmm_cv_r', 'test_r': 'bsbslmm_test_r'})
    bslmm = df[df.method == 'BSLMM'][['gene_id','chrom','cv_r','test_r']].rename(
        columns={'cv_r': 'bslmm_cv_r', 'test_r': 'bslmm_test_r'})
    return bsbslmm.merge(bslmm, on=['gene_id','chrom'], how='outer')


# =============================================================================
# Figure 3 — cis-architecture + TSS-prior diagnostics (6 panels, a–f)
# =============================================================================
def fig_arch_tss(df, panel):
    """Single 2×3 figure that consolidates the architecture decomposition
    (top row, panels A–C) and the TSS-distance-prior validation (bottom
    row, panels D–F) into one Figure 3.

    Replaces the earlier two-PDF layout (`Fig_03a_arch_decomposition.pdf`
    and `Fig_03b_tss_prior_validation.pdf`), which the manuscript treated
    as one figure but actually produced two files each starting from
    panel A. The single-PDF version aligns one-to-one with the per-panel
    discussion in main-text §3.4.
    """
    if panel is not None:
        df = df.merge(panel, on=['gene_id', 'chrom'], how='left')

    fig, axes = plt.subplots(
        2, 3, figsize=(WIDTH_DOUBLE * 1.22, 5.0),
        constrained_layout=False)
    fig.subplots_adjust(left=0.105, right=0.945, bottom=0.105, top=0.925,
                        wspace=0.34, hspace=0.42)

    # ---- Panel A — joint distribution of PVE (cis-h²) and PGE (sparse share) ----
    ax = axes[0, 0]
    sub = df.dropna(subset=['PVE', 'PGE'])
    hb = ax.hexbin(sub.PVE, sub.PGE, gridsize=35, cmap='Blues',
                   mincnt=1, bins='log')
    ax.axhline(0.5, color=color('bsBSLMM'), lw=0.6, linestyle='--', alpha=0.7)
    ax.axvline(CV_THRESHOLD, color='black', lw=0.5, linestyle=':', alpha=0.6)
    ax.set_xlabel('PVE (cis-h²)')
    ax.set_ylabel('PGE (sparse share)')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_title(f'cis-h² × sparseness (n={len(sub)})', fontsize=7)
    panel_label(ax, 'A')

    # ---- Panel B — PVE vs cv_r² (bsBSLMM) ----
    ax = axes[0, 1]
    if 'bsbslmm_cv_r' in df.columns:
        sub = df.dropna(subset=['PVE', 'bsbslmm_cv_r'])
        ax.scatter(sub.PVE, sub.bsbslmm_cv_r ** 2, s=4, alpha=0.3,
                   c=color('bsBSLMM'), edgecolors='none')
        ax.plot([0, 1], [0, 1], 'k--', alpha=0.4, lw=0.8, label='cv-r² = h²')
        ax.set_xlabel('Posterior PVE (cis-h²)')
        ax.set_ylabel('5-fold CV r²')
        ax.set_title(f'Heritability vs predictability (n={len(sub)})',
                     fontsize=7)
        ax.set_xlim(0, 1); ax.set_ylim(-0.05, 1)
        ax.legend(fontsize=6, loc='upper left')
    ax.grid(alpha=0.3)
    panel_label(ax, 'B')

    # ---- Panel C — #active blocks vs cv_r ----
    ax = axes[0, 2]
    if 'bsbslmm_cv_r' in df.columns:
        sub = df.dropna(subset=['n_active_blocks', 'bsbslmm_cv_r'])
        ax.scatter(sub.n_active_blocks + 0.5, sub.bsbslmm_cv_r,
                   s=4, alpha=0.3, c=color('bsBSLMM'), edgecolors='none')
        ax.set_xscale('log')
        ax.set_xlabel('Mean active blocks')
        ax.set_ylabel('5-fold CV r')
        ax.set_title('Active-set size vs prediction', fontsize=7)
    ax.grid(alpha=0.3)
    panel_label(ax, 'C')

    # ---- Panel D — distribution of learned β_coef ----
    ax = axes[1, 0]
    bc = df.beta_coef.dropna()
    ax.hist(bc, bins=60, color=color('bsBSLMM'), edgecolor='white', alpha=0.8)
    ax.axvline(0, color='black', linestyle='--', alpha=0.5, label='neutral')
    ax.axvline(bc.median(), color='black', linestyle='-', alpha=0.9,
               label=f'median = {bc.median():.2f}')
    pct_neg = (bc < 0).mean() * 100
    ax.set_xlabel(r'$\hat{\beta}_{\mathrm{coef}}$ (TSS-distance coef.)')
    ax.set_ylabel('# genes')
    ax.set_title(f'TSS-prior coefficient ({pct_neg:.0f}% < 0)', fontsize=7)
    ax.legend(fontsize=6, loc='upper left')
    panel_label(ax, 'D')

    # ---- Panel E — pooled |β| vs TSS-distance density (top-500 strong-signal) ----
    ax = axes[1, 1]
    if 'bsbslmm_cv_r' in df.columns:
        cvr = df.dropna(subset=['bsbslmm_cv_r'])
        top_genes = cvr[cvr.bsbslmm_cv_r ** 2 >= CV_THRESHOLD] \
            .sort_values('bsbslmm_cv_r', ascending=False).head(500)
    else:
        top_genes = df.head(500)
    distances = []
    abs_betas = []
    for _, row in top_genes.iterrows():
        gid = row['gene_id']; c = row['chrom']
        beta_path = f'results/benchmark_G/bsbslmm_fulldev_chr{c}/chr{c}/{gid}/beta.npz'
        info_path = f'data/real_G/chr{c}/{gid}/gene_info.json'
        if not (os.path.exists(beta_path) and os.path.exists(info_path)):
            continue
        try:
            npz = np.load(beta_path, allow_pickle=True)
            beta = npz['beta']
            q025 = npz['beta_q025']; q975 = npz['beta_q975']
            positions = npz['positions']
            tss = json.load(open(info_path))['gene_start']
            active = (q025 > 0) | (q975 < 0)
            if not active.any():
                continue
            d = np.abs(positions[active] - tss) / 1e6
            distances.extend(d.tolist())
            abs_betas.extend(np.abs(beta[active]).tolist())
        except Exception:
            pass
    if len(distances) > 50:
        d = np.array(distances); b = np.array(abs_betas)
        hb = ax.hexbin(d, b, gridsize=40, cmap='Blues', mincnt=1, bins='log')
        ax.set_xlabel('|SNP − TSS| (Mb)')
        ax.set_ylabel(r'$|\hat\beta|$ posterior mean')
        ax.set_title(f'Effect size vs TSS distance (n={len(distances)})',
                     fontsize=7)
        ax.set_xlim(0, 1.0)
    ax.grid(alpha=0.3)
    panel_label(ax, 'E')

    # ---- Panel F — |β_coef| vs Δ test_r over BSLMM (per gene) ----
    ax = axes[1, 2]
    if {'beta_coef', 'bsbslmm_test_r', 'bslmm_test_r'}.issubset(df.columns):
        m = df.dropna(subset=['beta_coef', 'bsbslmm_test_r', 'bslmm_test_r']).copy()
        m['delta_r'] = m.bsbslmm_test_r - m.bslmm_test_r
        m['abs_bc'] = np.abs(m.beta_coef)
        ax.scatter(m.abs_bc, m.delta_r, s=4, alpha=0.3,
                   c=color('bsBSLMM_block_only'), edgecolors='none')
        ax.axhline(0, color='black', lw=0.5)
        bins = np.linspace(0, m.abs_bc.quantile(0.95), 11)
        idx = np.digitize(m.abs_bc, bins)
        medians = [m.delta_r[idx == i].median() for i in range(1, len(bins))]
        ax.plot(0.5 * (bins[:-1] + bins[1:]), medians,
                color=color('bsBSLMM'), lw=1.5, label='binned median')
        ax.set_xlabel(r'$|\hat\beta_{\mathrm{coef}}|$ (TSS-prior strength)')
        ax.set_ylabel(r'$\Delta$ test r (bsBSLMM − BSLMM)')
        ax.set_title('TSS-prior strength vs gain', fontsize=7)
        ax.legend(fontsize=6, loc='upper right')
    ax.grid(alpha=0.3)
    panel_label(ax, 'F')

    out = os.path.join(OUT_DIR, 'Fig_03_arch_tss.pdf')
    fig.savefig(out); plt.close(fig)
    print(f'  arch+tss → {out}')

    # Save the per-gene summary CSV (key architecture stats).
    cols = ['gene_id', 'chrom', 'p', 'n_active_snps', 'n_active_blocks',
            'PVE', 'PGE', 'alpha', 'beta_coef', 'sigma_a2', 'sigma_b2']
    if 'bsbslmm_cv_r' in df.columns:
        cols += ['bsbslmm_cv_r', 'bslmm_cv_r',
                 'bsbslmm_test_r', 'bslmm_test_r']
    out_csv = os.path.join(ANALYSIS_DIR, 'arch_per_gene.csv')
    df[cols].to_csv(out_csv, index=False)
    print(f'  arch-csv → {out_csv}: {len(df)} genes')

    # Quick text summary
    print('\n--- Architecture summary (all 22 autosomes) ---')
    print(f'  Total genes                 : {len(df)}')
    print(f'  Genes with ≥1 active SNP    : {(df.n_active_snps >= 1).sum()} '
          f'({(df.n_active_snps >= 1).mean()*100:.1f}%)')
    print(f'  Genes with PGE ≥ 0.5 (sparse-dominant): {(df.PGE >= 0.5).sum()} '
          f'({(df.PGE >= 0.5).mean()*100:.1f}%)')
    print(f'  Genes with PGE < 0.1 (polygenic-dominant): {(df.PGE < 0.1).sum()} '
          f'({(df.PGE < 0.1).mean()*100:.1f}%)')
    sub_active = df[df.n_active_snps >= 1]
    print(f'\n  Among genes with active SNPs (n={len(sub_active)}):')
    print(f'    PGE median  : {sub_active.PGE.median():.3f}')
    print(f'    n_active median : {sub_active.n_active_snps.median():.2f}')
    print(f'\n  Overall PVE (cis-h²) median: {df.PVE.median():.3f} '
          f'IQR=[{df.PVE.quantile(0.25):.3f}, {df.PVE.quantile(0.75):.3f}]')


# =============================================================================
# Figure CASE — case studies (locuszoom-style |β| ± CI vs position)
# =============================================================================
def fig_case_studies(df, panel):
    """Two locus case studies, each shown as bsBSLMM-vs-BSLMM side-by-side.

    Case selection: pick genes with **multiple credibly-active SNPs** (95% CI
    excludes zero) so the sparse-cis story has visible structure, not the
    previous "largest Δr among any CV-pass gene" rule (which could select a
    polygenic gain gene with zero active SNPs and produce a near-empty
    figure). Case B is reserved for ERAP2 (single dominant eQTL — the
    classical sparse-locus example) so both architectures are illustrated.

    Each gene gets a stacked pair of panels sharing the x-axis (distance
    from TSS in Mb):
      top:    bsBSLMM β posterior mean with credible intervals;
      bottom: BSLMM β posterior mean with γ-based highlighting.
    Background dots are all SNPs (low alpha, neutral grey); credibly-active
    SNPs (bsBSLMM) and γ≥0.5 SNPs (BSLMM) are coloured by sign of β and
    drawn as stems + markers on top.
    """
    if panel is None:
        return
    m = df.merge(panel, on=['gene_id','chrom']).dropna(
        subset=['bsbslmm_test_r','bslmm_test_r'])
    m = m[(m.bsbslmm_test_r ** 2 >= CV_THRESHOLD) & (m.bslmm_test_r.notna())].copy()
    m['delta_r'] = m.bsbslmm_test_r - m.bslmm_test_r

    def _n_credibly_active(gid, chrom):
        """How many SNPs have a 95% posterior interval that excludes zero
        in the bsBSLMM fit. Counted directly from beta.npz rather than the
        PIP-thresholded `n_active_snps` in arch_per_gene.csv, because the
        figure draws stems by the same CI criterion."""
        p = f'results/benchmark_G/bsbslmm_fulldev_chr{chrom}/chr{chrom}/{gid}/beta.npz'
        if not os.path.exists(p):
            return 0
        try:
            npz = np.load(p, allow_pickle=True)
            return int(((npz['beta_q025'] > 0) | (npz['beta_q975'] < 0)).sum())
        except Exception:
            return 0

    # Case A: gene with the most credibly-active SNPs among strong-signal
    # bsBSLMM fits where bsBSLMM also beats BSLMM by ≥0.05 — guarantees
    # the panel has visible structure.
    strong = m[(m.bsbslmm_cv_r >= 0.4) & (m.delta_r >= 0.05) &
               (m.n_active_snps >= 3)].copy()
    if len(strong) == 0:
        return
    strong['n_ci_active'] = [_n_credibly_active(r.gene_id, int(r.chrom))
                              for _, r in strong.iterrows()]
    strong = strong.sort_values(['n_ci_active', 'delta_r'],
                                 ascending=[False, False])
    if len(strong) == 0:
        return
    case_A = strong.iloc[0]

    # Case B: ERAP2 (canonical single-effect cis-eQTL); fall back to IRF5
    # or OAS2 if missing, finally to the next-best multi-active candidate.
    case_B = None
    for symbol_target in ['ENSG00000164308',  # ERAP2
                          'ENSG00000128604',  # IRF5
                          'ENSG00000111335']: # OAS2
        cand = m[m.gene_id.str.startswith(symbol_target)]
        if len(cand) > 0:
            case_B = cand.iloc[0]; break
    if case_B is None and len(strong) > 1:
        case_B = strong.iloc[1]

    fig, axes = plt.subplots(2, 2, figsize=(WIDTH_DOUBLE, 4.8),
                             sharey='col', constrained_layout=True,
                             gridspec_kw={'wspace': 0.25, 'hspace': 0.16})

    def _plot_bsbslmm(ax, gid, chrom, tss):
        p = f'results/benchmark_G/bsbslmm_fulldev_chr{chrom}/chr{chrom}/{gid}/beta.npz'
        if not os.path.exists(p):
            ax.text(0.5, 0.5, 'no bsBSLMM beta', transform=ax.transAxes,
                    ha='center')
            return None
        npz = np.load(p, allow_pickle=True)
        beta = npz['beta']; q025 = npz['beta_q025']; q975 = npz['beta_q975']
        positions = npz['positions']
        d_mb = (positions - tss) / 1e6
        active = (q025 > 0) | (q975 < 0)
        # Background: every SNP as a small faint dot.
        ax.scatter(d_mb, beta, s=3, alpha=0.15, color='#9ca3af',
                   edgecolors='none', zorder=1)
        # Credibly-active SNPs: signed stems + error bars.
        if active.any():
            lo = np.maximum(beta - q025, 0)
            hi = np.maximum(q975 - beta, 0)
            sign_colors = np.where(beta[active] > 0,
                                   color('bsBSLMM'), color('BSLMM'))
            for xi, bi, lo_i, hi_i, sc in zip(
                d_mb[active], beta[active], lo[active], hi[active],
                sign_colors):
                ax.vlines(xi, 0, bi, color=sc, lw=1.4, alpha=0.85, zorder=2)
                ax.errorbar(xi, bi, yerr=[[lo_i], [hi_i]],
                            fmt='o', ms=4.5, color=sc, mec='black',
                            mew=0.4, elinewidth=0.7, capsize=2, zorder=3)
        return int(active.sum())

    def _plot_bslmm(ax, gid, chrom, tss):
        p = f'results/benchmark_G/bslmm_fulldev/chr{chrom}/{gid}/beta.npz'
        if not os.path.exists(p):
            ax.text(0.5, 0.5, 'no BSLMM beta', transform=ax.transAxes,
                    ha='center')
            return None
        npz = np.load(p, allow_pickle=True)
        beta = npz['beta']
        positions = npz['positions']
        d_mb = (positions - tss) / 1e6
        # BSLMM stores γ (per-SNP PIP). Highlight γ ≥ 0.5 as "active" since
        # BSLMM doesn't carry a credible interval in beta.npz.
        gamma = npz['gamma'] if 'gamma' in npz else np.zeros_like(beta)
        active = gamma >= 0.5
        ax.scatter(d_mb, beta, s=3, alpha=0.15, color='#9ca3af',
                   edgecolors='none', zorder=1)
        if active.any():
            sign_colors = np.where(beta[active] > 0,
                                   color('bsBSLMM'), color('BSLMM'))
            for xi, bi, sc in zip(d_mb[active], beta[active], sign_colors):
                ax.vlines(xi, 0, bi, color=sc, lw=1.4, alpha=0.85, zorder=2)
                ax.plot(xi, bi, 'o', ms=4.5, color=sc, mec='black',
                        mew=0.4, zorder=3)
        return int(active.sum())

    for col, case, lbl in [(0, case_A, 'A'), (1, case_B, 'B')]:
        if case is None:
            continue
        gid = case.gene_id; c = int(case.chrom)
        info_path = f'data/real_G/chr{c}/{gid}/gene_info.json'
        if not os.path.exists(info_path):
            for r in (0, 1):
                axes[r, col].text(0.5, 0.5, f'{gid}: no gene_info',
                                  transform=axes[r, col].transAxes,
                                  ha='center')
            continue
        info = json.load(open(info_path))
        tss = info['gene_start']
        gene_name = info.get('gene_name', '?')

        n_active_bs = _plot_bsbslmm(axes[0, col], gid, c, tss)
        n_active_bl = _plot_bslmm(axes[1, col], gid, c, tss)

        for r in (0, 1):
            ax = axes[r, col]
            ax.axvline(0, color='black', linestyle=':', lw=0.8,
                       alpha=0.7, zorder=0)
            ax.axhline(0, color='black', lw=0.4, zorder=0)
            ax.grid(alpha=0.25, lw=0.4)
            if r == 0:
                ax.tick_params(axis='x', labelbottom=False)
                ax.text(0.0, 1.22, gene_name,
                        transform=ax.transAxes, ha='left', va='bottom',
                        fontsize=8, fontweight='bold', clip_on=False)
                ax.text(0.0, 1.11, f'chr{c}, p={int(case.p)}',
                        transform=ax.transAxes, ha='left', va='bottom',
                        fontsize=6.6, clip_on=False)
                ax.text(0.0, 1.01,
                        (f'CV r: bsBSLMM={case.bsbslmm_cv_r:+.3f}, '
                         f'BSLMM={case.bslmm_cv_r:+.3f}, '
                         f'$\\Delta$r={case.delta_r:+.3f}'),
                        transform=ax.transAxes, ha='left', va='bottom',
                        fontsize=6.6, style='italic', clip_on=False)
                method_label = (f'bsBSLMM ({n_active_bs} active'
                                if n_active_bs is not None else 'bsBSLMM')
                ax.text(0.03, 0.06, method_label + ')',
                        transform=ax.transAxes, ha='left', va='bottom',
                        fontsize=7, color=color('bsBSLMM'),
                        fontweight='bold',
                        bbox=dict(facecolor='white', edgecolor='none',
                                  alpha=0.78, pad=1.2))
            else:
                ax.set_xlabel('Distance from TSS (Mb)')
                method_label = (f'BSLMM ({n_active_bl} γ≥0.5'
                                if n_active_bl is not None else 'BSLMM')
                ax.text(0.03, 0.06, method_label + ')',
                        transform=ax.transAxes, ha='left', va='bottom',
                        fontsize=7, color=color('BSLMM'),
                        fontweight='bold',
                        bbox=dict(facecolor='white', edgecolor='none',
                                  alpha=0.78, pad=1.2))
        axes[0, col].set_ylabel(r'$\hat\beta$ posterior mean')
        axes[1, col].set_ylabel(r'$\hat\beta$ posterior mean')
        panel_label(axes[0, col], lbl)

    out = os.path.join(OUT_DIR, 'Fig_S5_case_studies.pdf')
    fig.savefig(out); plt.close(fig)
    print(f'  case → {out}')

    # Save case-study metadata
    case_csv = os.path.join(ANALYSIS_DIR, 'case_studies.csv')
    pd.DataFrame([dict(case_A._asdict() if hasattr(case_A, '_asdict') else dict(case_A)),
                  dict(case_B._asdict() if hasattr(case_B, '_asdict') else dict(case_B))]).to_csv(
        case_csv, index=False)
    print(f'  case-csv → {case_csv}')


# =============================================================================
# Main
# =============================================================================
def main():
    print('=== Loading bsBSLMM fulldev metadata ===')
    df = load_bsbslmm_meta()
    print(f'  {len(df)} genes loaded across 22 chromosomes')
    print('=== Loading panel_long.csv ===')
    panel = load_panel()
    if panel is not None:
        print(f'  {len(panel)} per-gene panel rows')
    print()

    print('=== Figure 3: arch decomposition + TSS-prior validation (a-f) ===')
    fig_arch_tss(df, panel)
    print()
    print('=== Figure: case studies ===')
    fig_case_studies(df, panel)
    print('\nDone.')


if __name__ == '__main__':
    main()
