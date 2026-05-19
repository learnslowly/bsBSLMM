#!/usr/bin/env python3
"""
Per-gene case study figures for bsBSLMM benchmark (Outline Section 3.5.6).

Produces a 3-panel stacked figure for a given gene:
  Panel A: LD heatmap (upper triangle of |R|, block boundaries marked)
  Panel B: True vs predicted expression scatter (one color per method)
  Panel C: Coefficient comparison (beta vectors along genomic position,
           block boundaries as vertical dashed lines)

Usage:
    python scripts/case_study_G.py \
        --gene ENSG00000123456 \
        --data_dir data/real_G \
        --output_dir results/benchmark_G/case_studies

    # Batch mode:
    python scripts/case_study_G.py \
        --gene_list genes.txt \
        --data_dir data/real_G \
        --output_dir results/benchmark_G/case_studies

Per-method per-chr result dirs are resolved through ``bsbslmm.paths``
(which is anchored on $PROJECT_ROOT per README §1) — there is no
``--results_dir`` flag any more.
"""

import argparse
import json
import os
import sys
import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bsbslmm.blocks import compute_ld_matrix, partition_blocks
from bsbslmm.paths import method_fulldev_dir, method_test_dir, kgp_vcf, geuvadis_expr_test
from bsbslmm.data import (
    load_cis_genotypes_vcf, load_expression, align_samples, match_snps_by_allele,
)

# Display name → CSV/disk codename used by paths.method_fulldev_dir.
# bsBSLMM lives at  results/benchmark_G/bsbslmm_fulldev_chr{N}/chr{N}/{gid}/
# BSLMM/LASSO/BLUP at results/benchmark_G/{method}_fulldev/chr{N}/{gid}/
# Both layouts are encapsulated in paths.method_fulldev_dir.
METHODS = [
    ('bsBSLMM', 'bsbslmm'),
    ('BSLMM',   'bslmm'),
    ('LASSO',   'lasso'),
    ('BLUP',    'blup'),
]

METHOD_COLORS = {
    'bsBSLMM':  '#d62728',  # red
    'BSLMM':    '#9467bd',  # purple
    'LASSO':    '#ff7f0e',  # orange
    'BLUP':     '#2ca02c',  # green
}


def _palette(present_methods):
    """Reactive per-panel colour map.

    bsBSLMM and BSLMM keep their canonical hues. When only three methods
    are drawn (the cache misses one baseline) we *promote* whichever
    baseline is present into the green slot, so the three colours stay
    maximally separated. Without this, panels that drop BLUP show
    bsBSLMM (red) + BSLMM (purple) + LASSO (orange) — and the red-vs-orange
    pair is hard to discern at print scale (e.g. Supp Fig S1 RPS19P1).
    """
    p = dict(METHOD_COLORS)
    if len(present_methods) <= 3 and 'BLUP' not in present_methods \
            and 'LASSO' in present_methods:
        p['LASSO'] = METHOD_COLORS['BLUP']
    return p


def _find_gene_dir(data_dir, gene_id):
    """Find gene directory in chr-level layout. Returns (path, chrom) so
    callers can use the chromosome to address per-method per-chr result
    trees without re-walking the autosomes."""
    for c in range(1, 23):
        d = os.path.join(data_dir, f'chr{c}', gene_id)
        if os.path.isdir(d):
            return d, c
    return os.path.join(data_dir, gene_id), None


def _load_gene_data(data_dir, gene_id):
    """Load gene_data.npz and gene_info.json for a gene."""
    gene_dir, chrom = _find_gene_dir(data_dir, gene_id)
    npz_path = os.path.join(gene_dir, 'gene_data.npz')
    info_path = os.path.join(gene_dir, 'gene_info.json')

    if not os.path.exists(npz_path):
        raise FileNotFoundError(f"No gene_data.npz for {gene_id}")

    data = np.load(npz_path, allow_pickle=True)
    X = data['X']
    y = data['y']
    positions = data['positions']

    info = {}
    if os.path.exists(info_path):
        with open(info_path) as f:
            info = json.load(f)

    return X, y, positions, info, chrom


def _load_betas(gene_id, chrom):
    """Load beta vectors from each method's per-chr fulldev result tree."""
    betas = {}
    if chrom is None:
        return betas
    for display, codename in METHODS:
        beta_path = method_fulldev_dir(codename, chrom) / gene_id / 'beta.npz'
        if beta_path.exists():
            data = np.load(beta_path, allow_pickle=True)
            if 'beta' in data:
                betas[display] = data['beta']
    return betas


def _load_test_results(gene_id, chrom):
    """Load test_results.json for each method's per-chr test tree."""
    test_data = {}
    if chrom is None:
        return test_data
    for display, codename in METHODS:
        test_json = method_test_dir(codename, chrom) / gene_id / 'test_results.json'
        if test_json.exists():
            with open(test_json) as f:
                r = json.load(f)
                if r.get('status') == 'success':
                    test_data[display] = r
    return test_data


# --- Test-set prediction reconstruction (for case-study Panel B) -----------
# inference_bsbslmm.py only saves summary stats (test_pearson_r, test_r2, …)
# in test_results.json — not the y_obs / y_pred arrays. To populate the
# scatter panel we re-do the prediction step on the fly: cheap for one gene
# (single tabix query + dot product) and keeps the on-disk JSON unchanged.

_TEST_VCF_CACHE = {}      # chrom → (dosage, positions, ref, alt, samples)
_TEST_EXPR_CACHE = {}     # chrom → (expr_df, sample_ids)


def _load_test_expr(chrom):
    if chrom not in _TEST_EXPR_CACHE:
        _TEST_EXPR_CACHE[chrom] = load_expression(str(geuvadis_expr_test(chrom)))
    return _TEST_EXPR_CACHE[chrom]


def _predict_on_test(gene_id, chrom, gene_start, gene_end):
    """Compute (y_obs, {method: y_pred}) on the held-out test cohort for
    one gene. Mirrors scripts/inference_bsbslmm.py:_infer_one_gene but
    keeps everything in memory (no JSON write)."""
    expr_df, expr_samples = _load_test_expr(chrom)
    row = expr_df[expr_df['TargetID'] == gene_id]
    if len(row) == 0:
        return None, {}
    META = {'CHROM', 'GeneStart', 'GeneEnd', 'TargetID', 'GeneName'}
    expr_dict = {k: float(row.iloc[0][k]) for k in row.columns
                 if k not in META and not _isnan(row.iloc[0][k])}
    if not expr_dict:
        return None, {}
    # Test cis genotypes (per-gene, via tabix — cheap)
    test_X, test_pos, test_ref, test_alt, test_samples = load_cis_genotypes_vcf(
        str(kgp_vcf(chrom, 'test')), chrom, int(gene_start), int(gene_end),
        cis_window=1_000_000)
    if test_X.shape[1] == 0:
        return None, {}
    samples_with_expr = [s for s in expr_samples if s in expr_dict]
    geno_idx, _, common = align_samples(test_samples, samples_with_expr)
    if len(common) < 10:
        return None, {}
    y_obs = np.array([expr_dict[s] for s in common], dtype=np.float32)
    if y_obs.std() < 1e-8:
        return None, {}
    y_obs = (y_obs - y_obs.mean()) / y_obs.std()
    X_raw = test_X[geno_idx, :]
    X = X_raw - X_raw.mean(axis=0)
    sd = X.std(axis=0)
    var_mask = sd > 1e-6
    X_std = np.zeros_like(X)
    X_std[:, var_mask] = X[:, var_mask] / sd[var_mask]
    # Predict y_pred per method using its dev β + (allele-aware when possible).
    # Per-method npz robustness: a few BSLMM/LASSO chr20 files were re-saved
    # under numpy ≥2 and their pickled `ref`/`alt` object arrays cannot be
    # unpickled under numpy 1.x ("No module named 'numpy._core'"). The plain
    # numeric `beta` and `positions` arrays load fine (no pickle), so we
    # always try those first and fall back to position-only matching when
    # the allele arrays don't load.
    preds = {}
    for display, codename in METHODS:
        beta_path = method_fulldev_dir(codename, chrom) / gene_id / 'beta.npz'
        if not beta_path.exists():
            continue
        try:
            d = np.load(beta_path, allow_pickle=True)
            if 'beta' not in d.files or 'positions' not in d.files:
                continue
            beta = d['beta']
            dev_pos = d['positions']
        except Exception:
            continue
        dev_ref = dev_alt = None
        if 'ref' in d.files and 'alt' in d.files:
            try:
                dev_ref = d['ref']; dev_alt = d['alt']
            except (ModuleNotFoundError, ImportError, ValueError):
                # Pickled allele arrays unreadable under this numpy → drop
                # to position-only matching for this method.
                dev_ref = dev_alt = None
        if dev_ref is not None and dev_alt is not None:
            dev_idx, test_idx = match_snps_by_allele(
                dev_pos, dev_ref, dev_alt, test_pos, test_ref, test_alt)
        else:
            dev_lookup = {int(p): i for i, p in enumerate(dev_pos)}
            dev_idx, test_idx = [], []
            for j, tp in enumerate(test_pos.astype(int)):
                if tp in dev_lookup:
                    dev_idx.append(dev_lookup[tp]); test_idx.append(j)
            dev_idx = np.array(dev_idx, dtype=int)
            test_idx = np.array(test_idx, dtype=int)
        if len(dev_idx) < 5:
            continue
        matched = np.zeros(test_X.shape[1])
        matched[test_idx] = beta[dev_idx]
        preds[display] = X_std @ matched
    return y_obs, preds


def _isnan(v):
    try:
        return np.isnan(float(v))
    except Exception:
        return False


def _generate_case_study(gene_id, data_dir, output_dir):
    """Generate case study figure for one gene."""
    # Load data
    try:
        X, y, positions, info, chrom = _load_gene_data(data_dir, gene_id)
    except FileNotFoundError as e:
        print(f"  {gene_id}: skipped ({e})")
        return
    if chrom is None:
        print(f"  {gene_id}: chromosome not resolved, skipping")
        return

    n, p = X.shape
    gene_name = info.get('gene_name', gene_id)

    # Compute LD matrix and blocks
    R2 = compute_ld_matrix(X)
    R_abs = np.sqrt(np.clip(R2, 0, 1))  # |r|
    blocks = partition_blocks(
        positions, R2,
        r2_thresh=0.1, max_block_size=200, min_block_size=5,
    )

    # Load betas + test outputs from the per-chr per-method result trees
    # (paths.method_fulldev_dir / method_test_dir handle the bsBSLMM-vs-baseline
    # layout difference centrally — see paths.py docstring).
    betas = _load_betas(gene_id, chrom)
    if not betas:
        print(f"  {gene_id}: no beta files found, skipping")
        return

    test_data = _load_test_results(gene_id, chrom)
    # Reconstruct y_obs / y_pred for Panel B (test_results.json carries only
    # summary stats; the scatter needs the raw arrays). Cheap per-gene.
    test_y_obs, test_y_pred = (None, {})
    try:
        test_y_obs, test_y_pred = _predict_on_test(
            gene_id, chrom, info.get('gene_start'), info.get('gene_end'))
    except Exception as exc:
        import traceback
        print(f"  {gene_id}: test-set reconstruction failed:")
        traceback.print_exc()

    # Block boundary indices (for drawing lines)
    block_boundaries = []
    for b_idx in blocks:
        block_boundaries.append(b_idx[0])
    # Add end of last block
    if blocks:
        block_boundaries.append(blocks[-1][-1] + 1)

    # ---- Figure ----
    has_test = len(test_data) > 0
    n_panels = 3 if has_test else 2
    height_ratios = [1.0, 0.8, 0.8] if has_test else [1.0, 0.8]

    fig, axes = plt.subplots(
        n_panels, 1,
        figsize=(10, 3.5 * n_panels),
        gridspec_kw={'height_ratios': height_ratios},
    )
    if n_panels == 2:
        ax_ld, ax_coef = axes
        ax_scatter = None
    else:
        ax_ld, ax_scatter, ax_coef = axes

    fig.suptitle(f'{gene_id} ({gene_name})  |  n={n}, p={p}, {len(blocks)} blocks',
                 fontsize=12, fontweight='bold')

    # ---- Panel A: LD heatmap (upper triangle) ----
    # For large p, subsample for display
    if p <= 500:
        R_display = R_abs.copy()
        display_idx = np.arange(p)
    else:
        # Subsample to ~500 SNPs evenly spaced
        step = max(1, p // 500)
        display_idx = np.arange(0, p, step)
        R_display = R_abs[np.ix_(display_idx, display_idx)]

    # Mask lower triangle
    mask = np.triu(np.ones_like(R_display, dtype=bool), k=1)
    R_masked = np.where(mask, R_display, np.nan)

    im = ax_ld.imshow(R_masked, cmap='YlOrRd', vmin=0, vmax=1,
                      aspect='auto', interpolation='nearest')

    # Draw block boundaries
    for b_idx in blocks:
        start = b_idx[0]
        end = b_idx[-1]
        # Map to display coordinates
        if p > 500:
            step = max(1, p // 500)
            s_disp = start / step
            e_disp = end / step
        else:
            s_disp = start
            e_disp = end
        # Draw rectangle outline
        rect = plt.Rectangle(
            (s_disp - 0.5, s_disp - 0.5),
            e_disp - s_disp + 1, e_disp - s_disp + 1,
            fill=False, edgecolor='black', linewidth=0.8,
        )
        ax_ld.add_patch(rect)

    ax_ld.set_xlabel('SNP index')
    ax_ld.set_ylabel('SNP index')
    ax_ld.set_title('Panel A: LD heatmap (|r|, upper triangle)')
    cbar = fig.colorbar(im, ax=ax_ld, fraction=0.046, pad=0.04)
    cbar.set_label('|r|')

    # ---- Panel B: True vs predicted scatter on the held-out test cohort ----
    if ax_scatter is not None and test_y_obs is not None and test_y_pred:
        # Drop any method whose prediction is degenerate (constant), then
        # build the palette over only the methods that will actually be
        # drawn — so a missing BLUP causes LASSO to be promoted to green.
        ok_methods = [m for m in test_y_pred
                      if np.asarray(test_y_pred[m]).std() >= 1e-9]
        pal = _palette(ok_methods)
        any_pts = False
        for method_name in ok_methods:
            y_pred = np.asarray(test_y_pred[method_name], dtype=np.float64)
            r = float(np.corrcoef(test_y_obs, y_pred)[0, 1])
            color = pal.get(method_name, '#555')
            ax_scatter.scatter(test_y_obs, y_pred, s=14, alpha=0.55,
                               color=color, edgecolor='black', lw=0.2,
                               label=f"{method_name} (r={r:.3f})")
            any_pts = True
        if any_pts:
            xl = ax_scatter.get_xlim(); yl = ax_scatter.get_ylim()
            lo = min(xl[0], yl[0]); hi = max(xl[1], yl[1])
            ax_scatter.plot([lo, hi], [lo, hi], 'k--', lw=0.7, alpha=0.5)
        ax_scatter.set_xlabel('Observed expression (standardised)')
        ax_scatter.set_ylabel('Predicted expression')
        ax_scatter.set_title('Panel B: Test prediction')
        ax_scatter.legend(fontsize=8, frameon=False, loc='best')
        ax_scatter.spines[['top', 'right']].set_visible(False)
    elif ax_scatter is not None:
        ax_scatter.text(0.5, 0.5, 'No test results available',
                        transform=ax_scatter.transAxes, ha='center', va='center')
        ax_scatter.set_title('Panel B: Test prediction')

    # ---- Panel C: Coefficient comparison ----
    pos_mb = positions / 1e6  # Convert to Mb for readability

    # Same reactive palette rule as Panel B — only over methods whose β
    # is the right length for this gene's cis-window.
    panelC_methods = [m for m, b in betas.items() if len(b) == p]
    pal_c = _palette(panelC_methods)
    for method_name, beta in betas.items():
        color = pal_c.get(method_name, '#555')
        # Ensure beta length matches positions
        if len(beta) != p:
            continue
        # Stem-like plot: vertical lines from 0 to beta value
        markerline, stemlines, baseline = ax_coef.stem(
            pos_mb, beta, linefmt='-', markerfmt='o', basefmt='',
            label=method_name,
        )
        markerline.set_color(color)
        markerline.set_markersize(2)
        markerline.set_alpha(0.7)
        stemlines.set_color(color)
        stemlines.set_linewidth(0.5)
        stemlines.set_alpha(0.5)

    # Block boundaries as vertical dashed lines
    for b_idx in blocks:
        boundary_pos = positions[b_idx[0]] / 1e6
        ax_coef.axvline(boundary_pos, color='grey', ls='--', lw=0.4, alpha=0.5)

    ax_coef.axhline(0, color='black', lw=0.5)
    ax_coef.set_xlabel('Genomic position (Mb)')
    ax_coef.set_ylabel('Beta coefficient')
    ax_coef.set_title('Panel C: Coefficient comparison')
    ax_coef.legend(fontsize=8, frameon=False, loc='best')
    ax_coef.spines[['top', 'right']].set_visible(False)

    # Save as PDF (publication-grade vector output).
    gene_out_dir = os.path.join(output_dir, gene_id)
    os.makedirs(gene_out_dir, exist_ok=True)
    out_path = os.path.join(gene_out_dir, 'case_study.pdf')
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f"  {gene_id}: saved to {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Per-gene case study figures (Outline Section 3.5.6)")
    parser.add_argument('--gene', type=str, default=None,
                        help='Single gene ID to process')
    parser.add_argument('--gene_list', type=str, default=None,
                        help='File with one gene ID per line (batch mode)')
    parser.add_argument('--data_dir', type=str, default='data/real_G',
                        help='Prepared gene data directory')
    parser.add_argument('--output_dir', type=str,
                        default='results/benchmark_G/case_studies',
                        help='Output directory for case study figures')
    args = parser.parse_args()

    # Collect gene IDs to process
    gene_ids = []
    if args.gene:
        gene_ids.append(args.gene)
    if args.gene_list:
        if not os.path.exists(args.gene_list):
            print(f"Error: gene list file not found: {args.gene_list}")
            sys.exit(1)
        with open(args.gene_list) as f:
            for line in f:
                gid = line.strip()
                if gid and not gid.startswith('#'):
                    gene_ids.append(gid)

    if not gene_ids:
        print("Error: specify --gene or --gene_list")
        sys.exit(1)

    os.makedirs(args.output_dir, exist_ok=True)
    print(f"Generating case studies for {len(gene_ids)} gene(s) ...", flush=True)

    for gene_id in gene_ids:
        _generate_case_study(gene_id, args.data_dir, args.output_dir)

    print("Done.")


if __name__ == '__main__':
    main()
