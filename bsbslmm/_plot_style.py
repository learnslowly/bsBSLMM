"""Shared matplotlib style + method palette for bsBSLMM manuscript figures.

Importing this module at the top of any figure-generating script applies the
Nature/Nature-Methods submission-grade defaults once for the rest of the run.

Usage:
    from bsbslmm._plot_style import (
        apply_style, METHOD_PALETTE, color, panel_label,
        WIDTH_SINGLE, WIDTH_DOUBLE, disp,
    )
    apply_style()
"""
import matplotlib as mpl
import matplotlib.transforms as _mtransforms


# Nature column widths in inches (single-col 89mm, double-col 183mm).
WIDTH_SINGLE = 89 / 25.4   # 3.504"
WIDTH_DOUBLE = 183 / 25.4  # 7.205"


# Map raw method codenames (in CSVs) to user-facing display labels.
DISPLAY = {
    'BSLMM': 'BSLMM', 'LASSO': 'LASSO', 'BLUP': 'BLUP',
    'TIGAR_EN': 'TIGAR EN', 'TIGAR_DPR': 'TIGAR DPR',
    'TIGAR EN': 'TIGAR EN', 'TIGAR DPR': 'TIGAR DPR',
    'bsBSLMM': 'bsBSLMM', 'bsBSLMM_block_only': 'bsBSLMM (block-only)',
    'bsBSLMM_native': 'bsBSLMM (C++)',
    # all-lowercase aliases (the canonical name in newly-written CSVs:
    # speed_benchmark.py and the per-chunk CV writers use lowercase)
    'bsbslmm': 'bsBSLMM', 'bsbslmm_block_only': 'bsBSLMM (block-only)',
    'bsbslmm_native': 'bsBSLMM (C++)',
    'bslmm': 'BSLMM', 'lasso': 'LASSO', 'blup': 'BLUP',
    'tigar_en': 'TIGAR EN', 'tigar_dpr': 'TIGAR DPR',
}


# Canonical six-colour palette used throughout the manuscript figures.
# Inspired by Nature Publishing Group / ggsci's `npg` scheme.
NPG_PALETTE = [
    '#e64b35',  # red-orange — focal / bsBSLMM
    '#4dbbd5',  # cyan-blue
    '#00a087',  # teal-green
    '#b9cc98',  # muted green
    '#f39b7f',  # salmon (same warm family as the focal red)
    '#a15d84',  # muted purple
]


# Unified method palette — used across every figure in the manuscript.
# Focal method (bsBSLMM) gets the saturated red; baselines fan out across
# the remaining five colours. The two bsBSLMM variants (block-only and
# native C++) share the warm-red family so they group visually:
#   bsBSLMM         → red       (#e64b35)
#   bsBSLMM block-only → darker red (#a8362b) — partial-model sibling
#   bsBSLMM native (C++) → same red as bsBSLMM; distinguished by marker
METHOD_PALETTE = {
    'bsBSLMM':            '#e64b35',
    'bsBSLMM_block_only': '#a8362b',
    'bsBSLMM_native':     '#a15d84',
    'BSLMM':              '#4dbbd5',
    'LASSO':              '#00a087',
    'BLUP':               '#b9cc98',
    'TIGAR_EN':           '#f39b7f',
    'TIGAR_DPR':          '#a15d84',
    # space-form aliases
    'TIGAR EN': '#f39b7f', 'TIGAR DPR': '#a15d84',
    'bsBSLMM (C++)': '#a15d84',
    # lowercase aliases (sim CSVs use lowercase)
    'bsbslmm': '#e64b35', 'bsbslmm_block_only': '#a8362b',
    'bsbslmm_native': '#a15d84',
    'bslmm': '#4dbbd5', 'lasso': '#00a087', 'blup': '#b9cc98',
    'tigar_en': '#f39b7f', 'tigar_dpr': '#a15d84',
}


def disp(m):
    """Map an internal method code to its publication display name."""
    return DISPLAY.get(m, m)


def color(m):
    """Look up the canonical color for a method (default mid-grey if unknown)."""
    return METHOD_PALETTE.get(m, '#888888')


def panel_label(ax, label, x_offset_pt=-22, y_offset_pt=12, fontsize=10):
    """Place a bold panel label (A, B, C, ...) *outside* the axes box,
    above-left of the subplot's plot area — the canonical Nature placement
    that doesn't overlap data or tick labels.

    Implementation follows the matplotlib-recommended ScaledTranslation
    recipe (https://stackoverflow.com/q/25543978): start at the axes
    upper-left corner (axes-fraction 0, 1), then offset by
    (x_offset_pt, y_offset_pt) measured in points (1 pt = 1/72 in) via
    fig.dpi_scale_trans. Point-based offsets stay consistent across
    figure sizes and aspect ratios.

    Defaults (-22 pt, +7 pt) place the label clear of the y-axis tick
    labels in single- and double-column figures alike. Pass explicit
    values if a particular subplot needs more room (e.g. a y-label that
    extends further left).
    """
    fig = ax.figure
    trans = _mtransforms.ScaledTranslation(
        x_offset_pt / 72.0, y_offset_pt / 72.0, fig.dpi_scale_trans)
    ax.text(0.0, 1.0, label, transform=ax.transAxes + trans,
            fontsize=fontsize, fontweight='bold',
            va='bottom', ha='right', clip_on=False)


def apply_style():
    """Apply manuscript-style rcParams (idempotent — safe to call multiple times).

    Sets:
      - Arial font family with editable text in PDF/SVG
      - 7pt body, 8pt titles, 6.5pt ticks
      - Hidden top/right spines, thin axes lines
      - 600 dpi raster export by default
    """
    mpl.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans', 'sans-serif'],
        'svg.fonttype': 'none',     # editable text in SVG
        'pdf.fonttype': 42,         # editable TrueType text in PDF
        'font.size': 7,
        'axes.titlesize': 8,
        'axes.labelsize': 7,
        'xtick.labelsize': 6.5,
        'ytick.labelsize': 6.5,
        'legend.fontsize': 6.5,
        'axes.spines.right': False,
        'axes.spines.top': False,
        'axes.linewidth': 0.6,
        'xtick.major.width': 0.6,
        'ytick.major.width': 0.6,
        'legend.frameon': False,
        'savefig.dpi': 600,
        'figure.dpi': 100,
        # Auto-expand the saved bounding box to include any title or panel
        # label that overflows the figure box, so right-edge subplot titles
        # are never clipped.
        'savefig.bbox': 'tight',
        'savefig.pad_inches': 0.05,
    })
