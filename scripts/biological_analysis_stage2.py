#!/usr/bin/env python3
"""Stage 2 biological enrichment — bsBSLMM vs BSLMM active SNPs across
   three independent annotation tracks:

      1. GWAS Catalog (1.1 M GRCh38 trait-variant associations, point-in-set)
      2. ENCODE GM12878 DNase narrowPeak (open chromatin, point-in-interval)
      3. ENCODE GM12878 H3K27ac narrowPeak (active enhancer, point-in-interval)
      4. GTEx v8 LCL significant cis-eQTLs (point-in-set, if available locally)

Foreground sets (per method):
  - bsBSLMM: SNPs whose 95% posterior CI excludes 0
  - BSLMM        : SNPs with posterior gamma > 0.5

Background per method = ALL cis-SNPs from the same set of genes as that method's
foreground (so background is method-comparable, not biased toward
strongly-fittable genes).

Fold enrichment = P(active ∈ track) / P(any-cis ∈ track), with bootstrap
over genes for 95% CI.

Outputs:
  - manuscript/figures/Fig_04_enrichment.pdf  (multi-track fold-enrichment)
  - results/benchmark_G/analysis_biology_stage2/enrichment_summary.csv
  - results/benchmark_G/analysis_biology_stage2/top_recovered_gwas_snps.csv
"""
import os, sys, json, glob, gzip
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
ANALYSIS_DIR = 'results/benchmark_G/analysis_biology_stage2'
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(ANALYSIS_DIR, exist_ok=True)

GWAS_TSV = 'data/annotations/gwas-catalog-download-associations-v1.0-full.tsv'
DNASE_BED = 'data/annotations/encode/GM12878_DNase.bed.gz'
H3K27AC_BED = 'data/annotations/encode/GM12878_H3K27ac.bed.gz'
GTEX_LCL_GZ = 'data/annotations/gtex/Cells_EBV-transformed_lymphocytes.v8.signif_variant_gene_pairs.txt.gz'


def load_bed_intervals(path):
    """Load BED narrowPeak (gz) → dict[chrom_int] = sorted list of (start, end).
    Returns also a parallel dict[chrom_int] = sorted starts array for binary search."""
    print(f'Loading BED intervals: {path}', flush=True)
    by_chrom = {}
    with gzip.open(path, 'rt') as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            parts = line.split('\t')
            chrom_str = parts[0].lstrip('chr')
            try:
                c = int(chrom_str)
            except ValueError:
                continue
            try:
                start = int(parts[1]); end = int(parts[2])
            except (ValueError, IndexError):
                continue
            by_chrom.setdefault(c, []).append((start, end))
    starts_index = {}
    for c in by_chrom:
        by_chrom[c].sort(key=lambda x: x[0])
        starts_index[c] = (np.array([x[0] for x in by_chrom[c]]),
                           np.array([x[1] for x in by_chrom[c]]))
    n_intervals = sum(len(v) for v in by_chrom.values())
    print(f'  {n_intervals} intervals across {len(by_chrom)} autosomes', flush=True)
    return starts_index


def in_intervals(chrom, pos, intervals_index):
    """Test whether (chrom, pos) falls inside any interval. Binary search on
    sorted starts; if start[i] <= pos < end[i] for some i, return True."""
    if chrom not in intervals_index:
        return False
    starts, ends = intervals_index[chrom]
    i = np.searchsorted(starts, pos, side='right') - 1
    if i < 0:
        return False
    return pos < ends[i]


def in_intervals_vec(chrom, positions, intervals_index):
    """Vectorised: returns boolean mask same shape as positions."""
    if chrom not in intervals_index:
        return np.zeros(len(positions), dtype=bool)
    starts, ends = intervals_index[chrom]
    idx = np.searchsorted(starts, positions, side='right') - 1
    in_any = (idx >= 0)
    in_any[in_any] &= positions[in_any] < ends[idx[in_any]]
    return in_any


def load_gtex_lcl():
    """Load GTEx v8 LCL significant cis-eQTLs as set of (chrom_int, pos_int)."""
    if not os.path.exists(GTEX_LCL_GZ):
        return None
    print(f'Loading GTEx LCL eQTLs: {GTEX_LCL_GZ}', flush=True)
    df = pd.read_csv(GTEX_LCL_GZ, sep='\t', usecols=['variant_id'], dtype=str)
    # variant_id format: chrN_POS_REF_ALT_b38
    s = df['variant_id'].str.split('_', expand=True)
    s.columns = ['chrom_str', 'pos_str', 'ref', 'alt', 'build']
    s = s[s.chrom_str.str.startswith('chr')]
    s['chrom'] = s.chrom_str.str.lstrip('chr').replace({'X': None, 'Y': None, 'M': None}).pipe(pd.to_numeric, errors='coerce')
    s['pos'] = pd.to_numeric(s.pos_str, errors='coerce')
    s = s.dropna(subset=['chrom', 'pos'])
    s.chrom = s.chrom.astype(int); s.pos = s.pos.astype(int)
    snp_set = set(zip(s.chrom.values, s.pos.values))
    print(f'  {len(snp_set)} unique GTEx LCL significant variant loci', flush=True)
    return snp_set


def load_gwas_catalog():
    """Return set of (chrom_int, pos_int) tuples for GRCh38 GWAS Catalog SNPs."""
    print('Loading GWAS Catalog...', flush=True)
    df = pd.read_csv(GWAS_TSV, sep='\t', usecols=['CHR_ID','CHR_POS','DISEASE/TRAIT','MAPPED_GENE','SNPS'],
                     dtype=str, low_memory=False)
    df = df.dropna(subset=['CHR_ID','CHR_POS'])
    # Some rows have multiple CHR_POS or x;y syntax — keep only single-locus rows
    df = df[~df.CHR_POS.str.contains(';|x|×', na=False, regex=True)]
    df = df[df.CHR_ID.str.match(r'^\d{1,2}$', na=False)]   # autosomes only
    df['chrom'] = df.CHR_ID.astype(int)
    df['pos'] = pd.to_numeric(df.CHR_POS, errors='coerce')
    df = df.dropna(subset=['pos'])
    df['pos'] = df.pos.astype(int)
    print(f'  {len(df)} GWAS Catalog autosomal associations with valid GRCh38 (chrom, pos)',
          flush=True)
    snp_set = set(zip(df.chrom.values, df.pos.values))
    print(f'  {len(snp_set)} unique (chrom, pos) tuples', flush=True)
    return snp_set, df


def collect_active_sets():
    """Walk method-specific fulldev caches and return per-method dict
       gene_id → (chrom, positions, active_mask).

    Active-SNP definitions (kept as similar as possible across methods):
      - bsBSLMM   : 95 % posterior credible interval excludes zero
      - BSLMM     : posterior inclusion probability γ̂ > 0.5
      - TIGAR EN  : non-zero ES (natural Elastic-Net sparsity)
      - TIGAR DPR : top-K |ES| per gene (K = 5; DPR has no sparsity, but
                    only a small minority of cis-SNPs carry the bulk of
                    predictive signal). The threshold is documented in
                    the figure caption.
    """
    print('Collecting bsBSLMM active SNPs...', flush=True)
    bs = {}
    for c in range(1, 23):
        for f in glob.glob(f'results/benchmark_G/bsbslmm_fulldev_chr{c}/chr{c}/*/beta.npz'):
            try:
                npz = np.load(f, allow_pickle=True)
                pos = npz['positions']
                q025 = npz['beta_q025']; q975 = npz['beta_q975']
                active = (q025 > 0) | (q975 < 0)
                gid = os.path.basename(os.path.dirname(f))
                bs[gid] = (c, pos, active)
            except Exception:
                pass
    print(f'  {len(bs)} genes with bsBSLMM beta.npz', flush=True)

    print('Collecting BSLMM active SNPs...', flush=True)
    bslmm = {}
    for c in range(1, 23):
        for f in glob.glob(f'results/benchmark_G/bslmm_fulldev/chr{c}/*/beta.npz'):
            try:
                npz = np.load(f, allow_pickle=True)
                pos = npz['positions']
                gamma = npz['gamma']
                active = gamma > 0.5
                gid = os.path.basename(os.path.dirname(f))
                bslmm[gid] = (c, pos, active)
            except Exception:
                pass
    print(f'  {len(bslmm)} genes with BSLMM beta.npz', flush=True)

    print('Collecting TIGAR EN active SNPs (non-zero ES)...', flush=True)
    tigar_en = {}
    for c in range(1, 23):
        for f in glob.glob(f'results/benchmark_G/tigar_en_fulldev/chr{c}/*/beta.npz'):
            try:
                npz = np.load(f, allow_pickle=True)
                pos = npz['positions']
                beta = npz['beta']
                active = beta != 0
                gid = os.path.basename(os.path.dirname(f))
                tigar_en[gid] = (c, pos, active)
            except Exception:
                pass
    print(f'  {len(tigar_en)} genes with TIGAR EN beta.npz', flush=True)

    print('Collecting TIGAR DPR active SNPs (top-5 |ES|)...', flush=True)
    tigar_dpr = {}
    K_TOPK = 5
    for c in range(1, 23):
        for f in glob.glob(f'results/benchmark_G/tigar_dpr_fulldev/chr{c}/*/beta.npz'):
            try:
                npz = np.load(f, allow_pickle=True)
                pos = npz['positions']
                beta = np.abs(np.asarray(npz['beta'], dtype=np.float64))
                if (beta > 0).sum() == 0:
                    continue
                k = min(K_TOPK, int((beta > 0).sum()))
                # Pick the K largest |β| as the active set.
                idx = np.argpartition(-beta, k - 1)[:k]
                active = np.zeros(len(beta), dtype=bool)
                active[idx] = True
                gid = os.path.basename(os.path.dirname(f))
                tigar_dpr[gid] = (c, pos, active)
            except Exception:
                pass
    print(f'  {len(tigar_dpr)} genes with TIGAR DPR beta.npz', flush=True)

    # Sensitivity rule: bsBSLMM with the same top-K |β| heuristic that TIGAR
    # DPR uses, so all six methods can be compared on uniformly-sized active
    # sets. The headline bsBSLMM rule remains the 95 % CI; this one is a
    # sensitivity row only.
    print(f'Collecting bsBSLMM (top-{K_TOPK} |β|) active SNPs as sensitivity row...', flush=True)
    bsbslmm_topk = {}
    for c in range(1, 23):
        for f in glob.glob(f'results/benchmark_G/bsbslmm_fulldev_chr{c}/chr{c}/*/beta.npz'):
            try:
                npz = np.load(f, allow_pickle=True)
                pos = npz['positions']
                beta = np.abs(np.asarray(npz['beta'], dtype=np.float64))
                if (beta > 0).sum() == 0:
                    continue
                k = min(K_TOPK, int((beta > 0).sum()))
                idx = np.argpartition(-beta, k - 1)[:k]
                active = np.zeros(len(beta), dtype=bool)
                active[idx] = True
                gid = os.path.basename(os.path.dirname(f))
                bsbslmm_topk[gid] = (c, pos, active)
            except Exception:
                pass
    print(f'  {len(bsbslmm_topk)} genes with bsBSLMM beta.npz (top-{K_TOPK})', flush=True)

    return {'BSLMM': bslmm, 'bsBSLMM': bs,
            'TIGAR EN': tigar_en, 'TIGAR DPR': tigar_dpr,
            'bsBSLMM (top-5 |β|)': bsbslmm_topk}


def hit_counts_multi(active_dict, tracks):
    """For each gene, count active and total hits against each annotation track.
    Vectorised — uses numpy.isin for sets, vectorised binary search for intervals.
    """
    # Pre-build per-chrom set arrays for set-tracks (faster numpy.isin than per-SNP)
    set_arrays = {}
    for name, (kind, db) in tracks.items():
        if kind == 'set':
            by_chrom = {}
            for c, p in db:
                by_chrom.setdefault(c, []).append(p)
            set_arrays[name] = {c: np.array(sorted(set(v))) for c, v in by_chrom.items()}

    rows = []
    for gid, (c, pos, active) in active_dict.items():
        n_active = int(active.sum())
        n_total = len(pos)
        if n_total == 0:
            continue
        active_pos = pos[active].astype(np.int64) if n_active > 0 else np.array([], dtype=np.int64)
        all_pos = pos.astype(np.int64)
        row = dict(gene_id=gid, chrom=c, n_active=n_active, n_total=n_total)
        for name, (kind, db) in tracks.items():
            if kind == 'set':
                arr = set_arrays[name].get(c, np.array([], dtype=np.int64))
                if len(arr) == 0:
                    n_a = n_t = 0
                else:
                    n_a = int(np.isin(active_pos, arr, assume_unique=False).sum())
                    n_t = int(np.isin(all_pos, arr, assume_unique=False).sum())
            else:
                if n_active > 0:
                    n_a = int(in_intervals_vec(c, active_pos, db).sum())
                else:
                    n_a = 0
                n_t = int(in_intervals_vec(c, all_pos, db).sum())
            row[f'n_active_hit_{name}'] = n_a
            row[f'n_total_hit_{name}'] = n_t
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_fold_track(df_method, track_name, n_boot=1000, seed=42):
    """Bootstrap over genes for fold-enrichment (active rate / background rate)
    for a single annotation track."""
    rng = np.random.RandomState(seed)
    a_col = f'n_active_hit_{track_name}'; t_col = f'n_total_hit_{track_name}'
    sub = df_method[df_method.n_active > 0]
    if len(sub) == 0 or a_col not in sub.columns:
        return float('nan'), float('nan'), float('nan')
    a_hit = sub[a_col].sum(); a_tot = sub.n_active.sum()
    b_hit = sub[t_col].sum(); b_tot = sub.n_total.sum()
    if a_tot == 0 or b_tot == 0 or b_hit == 0:
        return float('nan'), float('nan'), float('nan')
    obs = (a_hit / a_tot) / (b_hit / b_tot)
    bs = []
    n = len(sub)
    for _ in range(n_boot):
        idx = rng.randint(0, n, n)
        s = sub.iloc[idx]
        ah = s[a_col].sum(); at = s.n_active.sum()
        bh = s[t_col].sum(); bt = s.n_total.sum()
        if at > 0 and bt > 0 and bh > 0:
            bs.append((ah / at) / (bh / bt))
    bs = np.array(bs)
    return float(obs), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def plot_enrichment(summary, out_path):
    """Render Fig_04_enrichment.pdf from a long enrichment_summary DataFrame
    (columns: method, track, fold_enrichment, ci_low, ci_high)."""
    track_names = list(summary.track.drop_duplicates())
    n_tracks = len(track_names)
    method_order = ['BSLMM', 'TIGAR EN', 'TIGAR DPR', 'bsBSLMM']
    methods = [m for m in method_order if m in set(summary.method)]
    n_methods = len(methods)
    fig, ax = plt.subplots(figsize=(WIDTH_DOUBLE, 3.4), constrained_layout=True)
    bar_w = 0.8 / max(n_methods, 1)
    x = np.arange(n_tracks)
    for i, m in enumerate(methods):
        vals = []; errs_lo = []; errs_hi = []
        for t in track_names:
            sub = summary[(summary.method == m) & (summary.track == t)]
            if len(sub) == 0:
                vals.append(np.nan); errs_lo.append(0); errs_hi.append(0)
                continue
            row = sub.iloc[0]
            vals.append(row.fold_enrichment)
            errs_lo.append(row.fold_enrichment - row.ci_low)
            errs_hi.append(row.ci_high - row.fold_enrichment)
        offset = (i - (n_methods - 1) / 2) * bar_w
        ax.bar(x + offset, vals, bar_w,
               yerr=[errs_lo, errs_hi], capsize=2.5,
               color=color(m), edgecolor='black', linewidth=0.4, label=disp(m))
    ax.axhline(1, color='black', linestyle='--', alpha=0.6,
               lw=0.6, label='no enrichment')
    pretty = {'GWAS_Catalog':    'GWAS Catalog\n(disease/trait)',
              'DNase_GM12878':   'ENCODE GM12878\nDNase\n(open chromatin)',
              'H3K27ac_GM12878': 'ENCODE GM12878\nH3K27ac\n(active enhancer)',
              'GTEx_LCL_eQTL':   'GTEx v8 LCL\ncis-eQTL'}
    ax.set_xticks(x)
    ax.set_xticklabels([pretty.get(t, t) for t in track_names],
                        fontsize=6, ha='center')
    ax.set_ylabel('Fold enrichment\n(active vs all-cis background)')
    ymax = ax.get_ylim()[1]
    ax.set_ylim(0, ymax * 1.15)
    ax.legend(loc='upper center', ncol=n_methods + 1, fontsize=6,
              bbox_to_anchor=(0.5, 1.05), frameon=False)
    ax.grid(axis='y', alpha=0.3, lw=0.4)
    fig.savefig(out_path); plt.close(fig)
    print(f'Wrote {out_path}')


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--plot-only', action='store_true',
                    help='Skip annotation loading + bootstrap; re-render the figure '
                         'from existing enrichment_summary.csv only.')
    args = ap.parse_args()

    summary_csv = os.path.join(ANALYSIS_DIR, 'enrichment_summary.csv')
    out_pdf = os.path.join(OUT_DIR, 'Fig_04_enrichment.pdf')

    if args.plot_only:
        if not os.path.exists(summary_csv):
            raise SystemExit(f'--plot-only: {summary_csv} not found')
        summary = pd.read_csv(summary_csv)
        print(f'Loaded {summary_csv}: {len(summary)} rows')
        plot_enrichment(summary, out_pdf)
        return

    # === Load all annotation tracks ===
    print('=== Loading annotation tracks ===', flush=True)
    tracks = {}
    gwas_set, gwas_df = load_gwas_catalog()
    tracks['GWAS_Catalog'] = ('set', gwas_set)
    if os.path.exists(DNASE_BED):
        tracks['DNase_GM12878'] = ('intervals', load_bed_intervals(DNASE_BED))
    if os.path.exists(H3K27AC_BED):
        tracks['H3K27ac_GM12878'] = ('intervals', load_bed_intervals(H3K27AC_BED))
    gtex_set = load_gtex_lcl()
    if gtex_set is not None:
        tracks['GTEx_LCL_eQTL'] = ('set', gtex_set)
    print(f'\nTracks loaded: {list(tracks.keys())}\n', flush=True)

    # === Load active sets ===
    actives = collect_active_sets()

    # === Count hits per gene per track ===
    print('\n=== Counting hits ===', flush=True)
    per_method_df = {}
    for m, active_dict in actives.items():
        if not active_dict:
            continue
        per_method_df[m] = hit_counts_multi(active_dict, tracks)
        df_m = per_method_df[m]
        print(f'  {m:<10}: {len(df_m)} genes, {int(df_m.n_active.sum())} active SNPs')
        for t in tracks:
            hits = int(df_m[f'n_active_hit_{t}'].sum())
            print(f'    {t:<20} {m} hits={hits}')

    # === Fold-enrichment per track ===
    print('\n=== Fold-enrichment with bootstrap 95% CI ===', flush=True)
    summary_rows = []
    for t in tracks:
        line = f'  {t:<20}'
        for m, df_m in per_method_df.items():
            obs, lo, hi = bootstrap_fold_track(df_m, t)
            line += f'   {m}={obs:.2f}[{lo:.2f},{hi:.2f}]'
            ah = int(df_m[f'n_active_hit_{t}'].sum())
            tt = int(df_m.n_active.sum())
            bh = int(df_m[f'n_total_hit_{t}'].sum())
            bt = int(df_m.n_total.sum())
            summary_rows.append(dict(
                method=m, track=t,
                fold_enrichment=obs, ci_low=lo, ci_high=hi,
                n_active_snps=tt, n_active_hits=ah,
                active_hit_rate=ah/tt if tt > 0 else float('nan'),
                background_hit_rate=bh/bt if bt > 0 else float('nan'),
            ))
        print(line)

    summary = pd.DataFrame(summary_rows)
    summary_csv = os.path.join(ANALYSIS_DIR, 'enrichment_summary.csv')
    summary.to_csv(summary_csv, index=False)
    print(f'\nWrote {summary_csv}')

    # === Multi-panel plot ===
    plot_enrichment(summary, out_pdf)

    # === Top bsBSLMM-recovered, BSLMM-missed GWAS-hit SNPs ===
    print('\n=== Top SNPs recovered by bsBSLMM in GWAS Catalog (BSLMM missed) ===')
    bslmm = actives.get('BSLMM', {})
    bs = actives.get('bsBSLMM', {})
    bslmm_active_set = set()
    for gid, (c, pos, active) in bslmm.items():
        for p in pos[active]:
            bslmm_active_set.add((c, int(p), gid))
    bsbslmm_active_set = set()
    for gid, (c, pos, active) in bs.items():
        for p in pos[active]:
            bsbslmm_active_set.add((c, int(p), gid))
    recovered = [(c, p, gid) for c, p, gid in bsbslmm_active_set
                 if (c, p) in gwas_set and (c, p, gid) not in bslmm_active_set]
    print(f'  {len(recovered)} SNP-gene pairs uniquely recovered by bsBSLMM in GWAS Catalog')

    gwas_lookup = {}
    for _, r in gwas_df.iterrows():
        key = (r.chrom, r.pos)
        if key not in gwas_lookup:
            gwas_lookup[key] = (r['DISEASE/TRAIT'], r.get('MAPPED_GENE', ''), r.get('SNPS', ''))

    rec_rows = []
    for c, p, gid in recovered:
        trait, mapped, rsid = gwas_lookup.get((c, p), ('?', '', ''))
        gene_name = '?'
        info_path = f'data/real_G/chr{c}/{gid}/gene_info.json'
        if os.path.exists(info_path):
            try:
                gene_name = json.load(open(info_path)).get('gene_name', '?')
            except Exception:
                pass
        rec_rows.append(dict(chrom=c, position=p, gene_id=gid, gene_name=gene_name,
                             rsid=rsid, mapped_gene=mapped, trait=trait))
    rec_df = pd.DataFrame(rec_rows).drop_duplicates(['chrom','position','gene_id']).sort_values(['chrom','position']).head(50)
    rec_csv = os.path.join(ANALYSIS_DIR, 'top_recovered_gwas_snps.csv')
    rec_df.to_csv(rec_csv, index=False)
    print(f'Wrote {rec_csv}: {len(rec_df)} rows (top 50)')


if __name__ == '__main__':
    main()
