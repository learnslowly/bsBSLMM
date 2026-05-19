"""Central path resolution for bsBSLMM.

All external paths are anchored to environment variables documented in
README.md §1 / PIPELINE.md §0.1. Every Python entrypoint that touches an
external dataset, an HPC scratch dir, or a TIGAR cache must import from
here rather than hard-coding a path or shipping a literal ``${VAR}``
placeholder string into argparse.

Resolution order for each variable:
    1. ``os.environ[VAR]`` if set and non-empty
    2. The fallback baked in below (matches the LONI QB4 layout used to
       develop bsBSLMM; override via env var on a fresh cluster).

The fallbacks are deliberately *real* paths rather than placeholders so
that scripts can be invoked without environment setup on the original
development cluster. On a fresh clone, set the env vars (or source
config/cluster.env after extending it) before running anything.

Usage
-----
    from bsbslmm.paths import (
        PROJECT_ROOT, DATA_DIR, TIGAR_ROOT,
        tigar_results_dir, geuvadis_expr_test, kgp_vcf,
        method_fulldev_dir, method_test_dir,
        analysis_dir,
    )
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional


def _env(name: str, fallback: str) -> Path:
    val = os.environ.get(name, '').strip()
    return Path(val) if val else Path(fallback)


# --- Anchor variables (mirrors README §1 / PIPELINE §0.1) ----------------

PROJECT_ROOT = _env('PROJECT_ROOT', str(Path(__file__).resolve().parent.parent))
DATA_DIR     = _env('DATA_DIR',     '/path/to/data')
TIGAR_ROOT   = _env('TIGAR_ROOT',   '/path/to/TIGAR')
CONDA_ROOT   = _env('CONDA_ROOT',   '/path/to/miniconda3')
CONDA_ENV       = os.environ.get('CONDA_ENV',       'bsbslmm_env')
CONDA_ENV_GEMMA = os.environ.get('CONDA_ENV_GEMMA', 'gemma_env')


# --- External data: GEUVADIS expression -----------------------------------

def geuvadis_expr_train(chrom: int) -> Path:
    return DATA_DIR / 'GEUVADIS/split/EUR' / f'GEUVADIS_chr{chrom}_EUR_train_gene_exp_peer_adjusted.txt'


def geuvadis_expr_test(chrom: int) -> Path:
    return DATA_DIR / 'GEUVADIS/split/EUR' / f'GEUVADIS_chr{chrom}_EUR_test_gene_exp_peer_adjusted.txt'


# --- External data: 1000 Genomes Phase 3 EUR VCFs -------------------------

def kgp_vcf(chrom: int, split: str) -> Path:
    """split ∈ {'train', 'val', 'test'}"""
    if split not in {'train', 'val', 'test'}:
        raise ValueError(f"split must be train|val|test, got {split!r}")
    return DATA_DIR / '1KGP/split' / f'1KGP_chr{chrom}_ALL_{split}.vcf.gz'


# --- TIGAR cache (panel comparison + ablation) ----------------------------

def tigar_results_root() -> Path:
    return TIGAR_ROOT / 'results'


def tigar_method_dir(method: str, chrom: int) -> Path:
    """method ∈ {'EN', 'DPR'} → elastic_net / dpr per-chrom subtree."""
    prefix = {'EN': 'elastic_net', 'DPR': 'dpr'}[method]
    return tigar_results_root() / f'{prefix}_GEUVADIS_EUR_chr{chrom}'


def tigar_geneinfo(method: str, chrom: int) -> Path:
    return tigar_method_dir(method, chrom) / f'CHR{chrom}_{method}_GeneInfo.txt'


def tigar_pred_grex(method: str, chrom: int) -> Path:
    return tigar_method_dir(method, chrom) / f'Pred_CHR{chrom}' / f'CHR{chrom}_Pred_GReX.txt'


# --- In-project results layout --------------------------------------------
# Per-method × per-chr cache layout follows PIPELINE.md §5.1:
#   bsBSLMM            → bsbslmm_{fulldev,test}_chr{N}/chr{N}/{gid}/
#   bsBSLMM block-only → bsbslmm_block_only_{fulldev,test}_chr{N}/chr{N}/{gid}/
#   BSLMM              → bslmm_{cv,test}/chr{N}/{gid}/
#   LASSO              → lasso_{cv,test}/chr{N}/{gid}/
#   BLUP               → blup_{cv,test}/chr{N}/{gid}/

_BENCHMARK = 'results/benchmark_G'

# Methods that use the per-chr top-level layout.
_PER_CHR_TOP = {'bsbslmm', 'bsbslmm_block_only'}


def benchmark_dir() -> Path:
    return PROJECT_ROOT / _BENCHMARK


def method_fulldev_dir(method: str, chrom: int) -> Path:
    """Return the directory holding {gid}/beta.npz for one method × chrom.

    method ∈ {'bsbslmm', 'bsbslmm_block_only', 'bslmm', 'lasso', 'blup'}.
    Resolves to either
        bsbslmm_fulldev_chr{N}/chr{N}/        (bsBSLMM family)
    or
        {method}_fulldev/chr{N}/              (BSLMM/LASSO/BLUP family).
    """
    method = method.lower()
    if method in _PER_CHR_TOP:
        return benchmark_dir() / f'{method}_fulldev_chr{chrom}' / f'chr{chrom}'
    return benchmark_dir() / f'{method}_fulldev' / f'chr{chrom}'


def method_test_dir(method: str, chrom: int) -> Path:
    """Mirror of method_fulldev_dir for the held-out-test outputs."""
    method = method.lower()
    if method in _PER_CHR_TOP:
        return benchmark_dir() / f'{method}_test_chr{chrom}' / f'chr{chrom}'
    return benchmark_dir() / f'{method}_test' / f'chr{chrom}'


def method_cv_dir(method: str, chrom: int) -> Path:
    """CV-results dir (BSLMM/LASSO/BLUP write per-gene cv_results.json here;
    bsBSLMM CSVs live one level up in benchmark_dir)."""
    method = method.lower()
    return benchmark_dir() / f'{method}_cv' / f'chr{chrom}'


# --- Analysis (post-hoc) output directories -------------------------------

def analysis_dir(stage: str) -> Path:
    """stage ∈ {'panel', 'ablation', 'biology_stage1', 'biology_stage2',
    'biology_stage3', 'simulation', 'speed'} per PIPELINE.md."""
    return benchmark_dir() / f'analysis_{stage}'


def panel_long_csv() -> Path:
    return analysis_dir('panel') / 'panel_long.csv'


def ablation_long_csv() -> Path:
    return analysis_dir('ablation') / 'ablation_long.csv'


# --- Per-gene cache (data/real_G/) ----------------------------------------

def gene_data_dir(chrom: int, gene_id: Optional[str] = None) -> Path:
    p = PROJECT_ROOT / 'data/real_G' / f'chr{chrom}'
    return p / gene_id if gene_id else p


def gene_list_file(chrom: int) -> Path:
    return PROJECT_ROOT / 'data/real_G' / f'gene_list_chr{chrom}.txt'
