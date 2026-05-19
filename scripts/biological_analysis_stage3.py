#!/usr/bin/env python3
"""Stage 3 — TWAS proof-of-concept on IBD GWAS (de Lange 2017, GCST004131).

For each method (BSLMM, bsBSLMM, LASSO, BLUP) and each gene, computes
gene-level Z-statistic via the SPrediXcan-style formula

    Z_gene = β̂^T z / sqrt(β̂^T LD β̂)

where β̂ is the per-method cis-effect vector, z is the GWAS Z-score vector
restricted to the gene's cis-SNPs (matched by (chrom,pos) and allele
orientation), and LD is the cis-window LD computed from the GEUVADIS train
genotypes (re-uses gene_data.npz).

Compares #significant genes (Bonferroni) across methods, lists top
bsBSLMM-unique TWAS hits.

Outputs:
  - manuscript/figures/Fig_15_twas_manhattan.pdf
  - manuscript/figures/Fig_16_twas_qq.pdf
  - results/benchmark_G/analysis_biology_stage3/twas_per_gene.csv
  - results/benchmark_G/analysis_biology_stage3/twas_summary.csv
  - results/benchmark_G/analysis_biology_stage3/top_bsbslmm_unique_hits.csv
"""
import os, sys, json, glob, gzip
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import norm, chi2

from bsbslmm._plot_style import (
    apply_style, METHOD_PALETTE, color, panel_label, disp,
    WIDTH_SINGLE, WIDTH_DOUBLE,
)
apply_style()

OUT_DIR = 'manuscript/figures'
ANALYSIS_DIR = 'results/benchmark_G/analysis_biology_stage3'
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(ANALYSIS_DIR, exist_ok=True)

GWAS_FILE = 'data/annotations/gwas_sumstats/IBD_deLange2017.h.tsv.gz'

METHODS = {
    'BSLMM':     lambda c, gid: f'results/benchmark_G/bslmm_fulldev/chr{c}/{gid}/beta.npz',
    'LASSO':     lambda c, gid: f'results/benchmark_G/lasso_fulldev/chr{c}/{gid}/beta.npz',
    'BLUP':      lambda c, gid: f'results/benchmark_G/blup_fulldev/chr{c}/{gid}/beta.npz',
    'TIGAR EN':  lambda c, gid: f'results/benchmark_G/tigar_en_fulldev/chr{c}/{gid}/beta.npz',
    'TIGAR DPR': lambda c, gid: f'results/benchmark_G/tigar_dpr_fulldev/chr{c}/{gid}/beta.npz',
    'bsBSLMM':   lambda c, gid: f'results/benchmark_G/bsbslmm_fulldev_chr{c}/chr{c}/{gid}/beta.npz',
}


def load_gwas():
    """Load GWAS sumstats → per-chrom dict of (sorted pos, z, effect_allele, other_allele).

    Conventions:
      - autosomes only (chrom in {1, ..., 22}); X/Y/MT and unplaced contigs dropped
      - rows missing position, alleles, beta, or SE are dropped (not silently coerced)
      - Z = β / SE (sign convention: positive Z ↔ increased trait per copy of effect allele)
      - per-chrom positions are sorted; this is required for np.searchsorted matching
        in twas_zscore. Alleles are uppercased once here so the inner loop can use
        cheap byte-level comparisons.
    """
    print(f'Loading {GWAS_FILE}...', flush=True)
    df = pd.read_csv(GWAS_FILE, sep='\t', usecols=[
        'hm_chrom', 'hm_pos', 'hm_other_allele', 'hm_effect_allele',
        'hm_beta', 'standard_error', 'p_value',
    ], dtype={'hm_chrom': str}, low_memory=False)
    df = df.dropna(subset=['hm_chrom', 'hm_pos', 'hm_beta', 'standard_error',
                           'hm_effect_allele', 'hm_other_allele'])
    df = df[df.hm_chrom.str.match(r'^\d{1,2}$')]
    df['chrom'] = df.hm_chrom.astype(int)
    df['pos'] = df.hm_pos.astype(int)
    df['z'] = df.hm_beta / df.standard_error.replace(0, np.nan)
    df = df.dropna(subset=['z'])
    print(f'  {len(df)} valid GWAS variants on autosomes', flush=True)
    out = {}
    for chrom, sub in df.groupby('chrom'):
        order = np.argsort(sub.pos.values)
        eff = np.char.upper(sub.hm_effect_allele.values[order].astype('<U4'))
        oth = np.char.upper(sub.hm_other_allele.values[order].astype('<U4'))
        out[int(chrom)] = {
            'pos': sub.pos.values[order].astype(np.int64),
            'z':   sub.z.values[order].astype(np.float64),
            'eff': eff,
            'oth': oth,
        }
        # invariant: positions sorted ascending
        assert np.all(np.diff(out[int(chrom)]['pos']) >= 0)
    print(f'  indexed across {len(out)} chromosomes (sorted by pos)', flush=True)
    return out


def standardize_X(X):
    X = X - X.mean(axis=0)
    sd = X.std(axis=0); sd[sd < 1e-10] = 1.0
    return X / sd


def twas_zscore(beta, positions, ref, alt, X_train, gwas_chrom_index):
    """SPrediXcan-style gene-level Z. Match SNPs by position to a sorted GWAS
    index, then by allele orientation. Flip the GWAS Z sign if alleles are
    swapped relative to the model. Strand-ambiguous palindromic SNPs (A/T,
    C/G) are dropped because their orientation cannot be inferred from
    allele letters alone — this is the standard SPrediXcan/PrediXcan
    convention (Barbeira et al. 2018).

    Returns
    -------
    Z          : float — gene-level TWAS Z-statistic, or NaN
    n_in_gwas  : int — # cis-SNPs found in GWAS by position
    n_used     : int — # SNPs that survived allele check + ambiguous filter
                       and contributed to Z
    """
    if gwas_chrom_index is None or len(beta) == 0:
        return np.nan, 0, 0
    g_pos = gwas_chrom_index['pos']
    g_z = gwas_chrom_index['z']
    g_eff = gwas_chrom_index['eff']
    g_oth = gwas_chrom_index['oth']

    p = positions.astype(np.int64)
    idx = np.searchsorted(g_pos, p)
    in_range = idx < len(g_pos)
    idx_clip = np.clip(idx, 0, len(g_pos)-1)
    matched = in_range & (g_pos[idx_clip] == p)
    n_in_gwas = int(matched.sum())
    if n_in_gwas == 0:
        return np.nan, 0, 0

    beta_m = beta[matched]
    # Vectorised upper-case via np.char on fixed-width strings (≈50× faster
    # than per-element listcomps and stable across object/str dtype mixes).
    ref_m = np.char.upper(np.asarray(ref[matched], dtype='<U4'))
    alt_m = np.char.upper(np.asarray(alt[matched], dtype='<U4'))
    g_idx = idx_clip[matched]
    g_eff_m = g_eff[g_idx]
    g_oth_m = g_oth[g_idx]
    z_m = g_z[g_idx].copy()

    same    = (alt_m == g_eff_m) & (ref_m == g_oth_m)
    flipped = (alt_m == g_oth_m) & (ref_m == g_eff_m)
    keep = same | flipped
    # Strand-ambiguous palindromic SNPs: A/T and C/G read the same on either
    # strand, so allele-letter comparison cannot detect a strand mismatch
    # from harmonisation. Drop them — see Barbeira 2018, Methods.
    ambiguous = (
        ((ref_m == 'A') & (alt_m == 'T')) | ((ref_m == 'T') & (alt_m == 'A')) |
        ((ref_m == 'C') & (alt_m == 'G')) | ((ref_m == 'G') & (alt_m == 'C'))
    )
    keep &= ~ambiguous
    n_used = int(keep.sum())
    if n_used == 0:
        return np.nan, n_in_gwas, 0

    z_m[flipped] *= -1
    z_use = z_m[keep]
    beta_use = beta_m[keep]
    snp_idx = np.where(matched)[0][keep]

    Xs = X_train[:, snp_idx]
    n = Xs.shape[0]
    # Z numerator = β'z; denominator = sqrt(β' R β) with R = X'X / n
    # (X is already standardised in standardize_X with population variance).
    Xb = Xs @ beta_use
    denom_sq = float(Xb @ Xb) / n
    if denom_sq <= 0:
        return np.nan, n_in_gwas, n_used
    Z = float(beta_use @ z_use) / np.sqrt(denom_sq)
    return Z, n_in_gwas, n_used


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--summary-only', action='store_true',
                    help='Skip TWAS Z computation; load existing twas_per_gene.csv '
                         'and re-emit summary, unique-hits, figures only.')
    args = ap.parse_args()

    per_gene_csv = os.path.join(ANALYSIS_DIR, 'twas_per_gene.csv')

    if args.summary_only:
        if not os.path.exists(per_gene_csv):
            sys.exit(f'--summary-only requires {per_gene_csv} to exist; run full pipeline first.')
        df = pd.read_csv(per_gene_csv)
        print(f'Loaded {len(df)} rows from {per_gene_csv} (summary-only mode)', flush=True)
    else:
        gwas_index = load_gwas()
        # Discover gene set: bsBSLMM is the lead method; iterate over its
        # available beta.npz files. Other methods (BSLMM/BLUP/LASSO) are
        # attempted per-gene and skipped where missing.
        bsbslmm_genes = []
        for c in range(1, 23):
            for f in glob.glob(f'results/benchmark_G/bsbslmm_fulldev_chr{c}/chr{c}/*/beta.npz'):
                gid = os.path.basename(os.path.dirname(f))
                bsbslmm_genes.append((c, gid))
        print(f'\nProcessing {len(bsbslmm_genes)} (chrom,gene) pairs', flush=True)

        rows = []
        n_done = 0
        n_skip_load = 0
        n_skip_shape = 0
        n_skip_alleles = 0
        for c, gid in bsbslmm_genes:
            gpath = f'data/real_G/chr{c}/{gid}/gene_data.npz'
            if not os.path.exists(gpath):
                n_skip_load += 1
                continue
            try:
                gnpz = np.load(gpath, allow_pickle=True)
                X = standardize_X(gnpz['X'].astype(np.float64))
            except Exception as e:
                n_skip_load += 1
                if n_skip_load <= 5:
                    print(f'  [load fail] chr{c}/{gid}: {type(e).__name__}: {e}',
                          flush=True)
                continue

            # ref/alt fallback from gene_data.npz: BSLMM was saved with a
            # newer numpy that pickles ref/alt under numpy._core, which the
            # runtime cannot unpickle. gene_data.npz uses a plain object
            # dtype that loads cleanly under any numpy.
            try:
                ref_g = np.char.upper(np.asarray(gnpz['ref'], dtype='<U4'))
                alt_g = np.char.upper(np.asarray(gnpz['alt'], dtype='<U4'))
            except Exception as e:
                ref_g = alt_g = None
                if n_skip_alleles <= 5:
                    print(f'  [allele load fail] chr{c}/{gid}: {type(e).__name__}: {e}',
                          flush=True)
                n_skip_alleles += 1

            for method, path_fn in METHODS.items():
                f = path_fn(c, gid)
                if not os.path.exists(f):
                    continue
                try:
                    npz = np.load(f, allow_pickle=True)
                    beta = npz['beta'].astype(np.float64)
                    positions = npz['positions']
                    try:
                        ref = np.char.upper(np.asarray(npz['ref'], dtype='<U4'))
                        alt = np.char.upper(np.asarray(npz['alt'], dtype='<U4'))
                    except Exception:
                        ref, alt = ref_g, alt_g
                    if ref is None or alt is None:
                        continue
                except Exception:
                    continue
                if beta.shape[0] != X.shape[1] or len(ref) != len(beta):
                    n_skip_shape += 1
                    continue
                Z, n_in_gwas, n_used = twas_zscore(
                    beta, positions, ref, alt, X, gwas_index.get(c))
                if not np.isnan(Z):
                    rows.append(dict(
                        method=method, chrom=c, gene_id=gid,
                        Z=Z, p=2*norm.sf(abs(Z)),
                        n_in_gwas=n_in_gwas,
                        n_used=n_used,
                        n_total=int(len(beta)),
                    ))
            n_done += 1
            if n_done % 1000 == 0:
                print(f'  {n_done}/{len(bsbslmm_genes)} genes processed', flush=True)

        print(f'\nSkip stats: load_fail={n_skip_load}, '
              f'shape_mismatch={n_skip_shape}, allele_dtype_fail={n_skip_alleles}',
              flush=True)

        df = pd.DataFrame(rows)
        df.to_csv(per_gene_csv, index=False)
        print(f'Wrote twas_per_gene.csv: {len(df)} rows', flush=True)

    # === Summary ===
    print('\n=== TWAS summary by method ===', flush=True)
    summary_rows = []
    for m in METHODS.keys():
        sub = df[df.method == m].dropna(subset=['Z'])
        if len(sub) == 0:
            continue
        n = len(sub)
        bonf = 0.05 / n
        sig = sub[sub.p < bonf]
        # genome-wide significant (p < 5e-8)
        gws = sub[sub.p < 5e-8]
        # genomic inflation λ
        chi2_med = float(np.median(sub.Z ** 2))
        gif = chi2_med / chi2.ppf(0.5, df=1)
        summary_rows.append(dict(
            method=m, n_genes=n,
            n_sig_bonf=len(sig), n_sig_gw=len(gws),
            bonf_threshold=bonf,
            genomic_inflation=gif,
            min_p=float(sub.p.min()),
        ))
        print(f'  {m:<14}: {n:5d} genes, '
              f'#sig (Bonf {bonf:.2e}) = {len(sig):4d}, '
              f'#sig (GW 5e-8) = {len(gws):4d}, '
              f'λ_GC = {gif:.3f}, min_p = {sub.p.min():.2e}')
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(ANALYSIS_DIR, 'twas_summary.csv'), index=False)

    # === bsBSLMM-unique hits ===
    # Definition: bsBSLMM passes the genome-wide bar (p < 5e-8) while BSLMM
    # either was not tested for this gene, or did not pass the same bar.
    # The previous filter required BSLMM p > 0.05 which is too strict — when
    # bsBSLMM crushes a gene to e.g. p=2.8e-22, BSLMM often still has p~1e-12,
    # well below 0.05, so it would be excluded from the "unique" list despite
    # being orders-of-magnitude weaker than bsBSLMM at the same gene.
    GW = 5e-8
    n_col = 'n_used' if 'n_used' in df.columns else 'n_matched'  # back-compat for old CSVs
    bsbslmm = df[df.method == 'bsBSLMM'][['gene_id','chrom','Z','p',n_col]].rename(
        columns={'Z':'bsbslmm_Z','p':'bsbslmm_p', n_col:'bsbslmm_n'})
    bslmm = df[df.method == 'BSLMM'][['gene_id','chrom','Z','p',n_col]].rename(
        columns={'Z':'bslmm_Z','p':'bslmm_p', n_col:'bslmm_n'})
    merged = bsbslmm.merge(bslmm, on=['gene_id','chrom'], how='outer')
    if len(merged) > 0:
        unique = merged[(merged.bsbslmm_p < GW) &
                        ((merged.bslmm_p.isna()) | (merged.bslmm_p >= GW))]
        unique = unique.sort_values('bsbslmm_p').head(30)
        # annotate gene_name
        names = []
        for _, r in unique.iterrows():
            info = f'data/real_G/chr{int(r.chrom)}/{r.gene_id}/gene_info.json'
            n = '?'
            if os.path.exists(info):
                try: n = json.load(open(info)).get('gene_name', '?')
                except: pass
            names.append(n)
        unique['gene_name'] = names
        unique.to_csv(os.path.join(ANALYSIS_DIR, 'top_bsbslmm_unique_hits.csv'),
                      index=False)
        print(f'\nWrote top_bsbslmm_unique_hits.csv ({len(unique)} rows)')

    # === Manhattan + QQ ===
    # The Manhattan and QQ figures are not referenced by the manuscript or
    # supplementary (the IBD-TWAS results are reported via Table 3 and the
    # per-gene CSVs above). The plotting block below is kept for ad-hoc
    # exploration but is skipped by default. Set MAKE_TWAS_FIGS=1 to
    # re-enable.
    if not os.environ.get('MAKE_TWAS_FIGS'):
        return
    methods = list(METHODS.keys())
    n_methods = len(methods)
    # 2 cols × 3 rows — each panel ~3.6" wide, plenty of room for ~22 chr ticks.
    n_cols = 2
    n_rows = (n_methods + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(WIDTH_DOUBLE, 1.7 * n_rows),
                             constrained_layout=True,
                             gridspec_kw={'hspace': 0.20, 'wspace': 0.20})
    axes_flat = list(np.atleast_1d(axes).flatten())
    for ax, m in zip(axes_flat, methods):
        sub = df[df.method == m].dropna(subset=['Z']).copy()
        if len(sub) == 0:
            continue
        sub = sub.sort_values(['chrom', 'gene_id']).reset_index(drop=True)
        per_chr_n = sub.groupby('chrom').size().reindex(range(1, 23), fill_value=0)
        chr_offset = per_chr_n.cumsum().shift(fill_value=0).to_dict()
        within = sub.groupby('chrom').cumcount()
        xs = sub.chrom.map(chr_offset).values + within.values
        method_c = color(m)
        ax.scatter(xs, -np.log10(sub.p.values), s=3, alpha=0.5,
                   c=['#888888' if c % 2 == 0 else method_c for c in sub.chrom],
                   edgecolors='none')
        bonf = 0.05 / len(sub)
        ax.axhline(-np.log10(bonf), color='red', lw=0.6, linestyle='--',
                   label='Bonferroni')
        ax.axhline(-np.log10(5e-8), color='blue', lw=0.5, linestyle=':',
                   label='GW (5e-8)')
        # Greedy thinning: walk left-to-right and keep a tick only if it is
        # ≥ MIN_SEP data units past the last kept tick. Small-arm chrs at the
        # right edge (17-22) cluster very tightly; this guarantees no two
        # labels overlap regardless of per-chr gene-count distribution.
        # Odd chrs (1,3,...,21) get major labeled ticks; even chrs (2,4,...,22)
        # get unlabeled minor ticks so the reader can still see they are present.
        major_pos = []
        major_lab = []
        minor_pos = []
        for c in range(1, 23):
            if per_chr_n[c] == 0:
                continue
            p = chr_offset[c] + per_chr_n[c] / 2
            if c % 2 == 1:
                major_pos.append(p)
                major_lab.append(str(c))
            else:
                minor_pos.append(p)
        ax.set_xticks(major_pos)
        ax.set_xticklabels(major_lab, fontsize=5.5, rotation=0)
        ax.set_xticks(minor_pos, minor=True)
        ax.tick_params(axis='x', which='minor', length=2, width=0.4)
        ax.set_xlim(-1, len(sub) + 1)
        ax.set_xlabel('Chromosome')
        ax.set_title(f'{disp(m)}  ({len(sub)} genes, {int((sub.p < bonf).sum())} sig)')
        ax.set_ylabel(r'$-\log_{10}(p)$')
        ax.legend(fontsize=5.5, loc='upper right')
        ax.grid(axis='y', alpha=0.2, lw=0.4)
    for ax in axes_flat[n_methods:]:
        ax.set_visible(False)
    fig.savefig(os.path.join(OUT_DIR, 'Fig_15_twas_manhattan.pdf'))
    plt.close(fig)
    print(f'Wrote Fig_15_twas_manhattan.pdf')

    # QQ plot — observed vs uniform expected p-values, both -log10 transformed.
    # (Axes are linear in -log10(p); this is the standard QQ convention, not a
    # log-axis.) Wider canvas + larger markers + faint per-method line make
    # the six methods easier to separate.
    fig, ax = plt.subplots(figsize=(WIDTH_DOUBLE * 0.55, WIDTH_DOUBLE * 0.55),
                           constrained_layout=True)
    max_exp = 0.0
    for m in methods:
        sub = df[df.method == m].dropna(subset=['p'])
        if len(sub) == 0: continue
        # np.sort gives ascending p ⇒ obs[0] = -log10(smallest p) is the
        # *largest* observed -log10p. Pair it with the *largest* expected
        # quantile -log10(0.5/n) by ranking expected quantiles from small p
        # outward: exp[i] = -log10((i+0.5)/n), so exp[0] = -log10(0.5/n)
        # is largest. The earlier np.arange(n_obs, 0, -1) paired smallest
        # expected with largest observed and produced a mirror-flipped QQ.
        obs = -np.log10(np.sort(sub.p.values))
        n_obs = len(obs)
        exp = -np.log10((np.arange(1, n_obs + 1) - 0.5) / n_obs)
        max_exp = max(max_exp, float(exp.max()))
        c = color(m)
        ax.plot(exp, obs, '-', lw=0.7, alpha=0.5, color=c)
        ax.plot(exp, obs, '.', ms=3.5, alpha=0.85, label=disp(m), color=c)
    obs_max = max((-np.log10(df[df.method == m].p.dropna().min())
                   for m in methods if len(df[df.method == m].dropna(subset=['p'])) > 0),
                  default=max_exp)
    ax.plot([0, max_exp], [0, max_exp], 'k--', alpha=0.4, lw=0.6)
    ax.set_xlim(0, max_exp * 1.05)
    ax.set_ylim(0, obs_max * 1.05)
    ax.set_xlabel(r'Expected $-\log_{10}(p)$')
    ax.set_ylabel(r'Observed $-\log_{10}(p)$')
    ax.legend(fontsize=6, loc='upper left', ncol=1)
    ax.grid(alpha=0.3, lw=0.4)
    fig.savefig(os.path.join(OUT_DIR, 'Fig_16_twas_qq.pdf'))
    plt.close(fig)
    print(f'Wrote Fig_16_twas_qq.pdf')


if __name__ == '__main__':
    main()
