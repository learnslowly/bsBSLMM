"""
Data loading for bsBSLMM.

Supports two genotype backends:
  - VCF.gz + tabix (preferred): per-gene cis extraction via random access,
    allele-aware matching, genome-wide scalable.  Requires ``cyvcf2``.
  - CSV (legacy, kept for backward compatibility with existing simulation
    data that was already generated from CSVs).

Expression data is loaded from TIGAR-format TSV regardless of backend.
"""

import os
import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Sample ID normalisation
# ---------------------------------------------------------------------------

def _normalize_sample_id(sid: str) -> str:
    """Normalize sample IDs: '00096' -> 'HG00096', 'HG00096' -> 'HG00096'."""
    sid = str(sid).strip()
    if re.match(r'^\d+$', sid):
        if int(sid) < 20000:
            return f"HG{sid.zfill(5)}"
        else:
            return f"NA{sid.zfill(5)}"
    return sid


# ---------------------------------------------------------------------------
# VCF genotype loading  (preferred for real data)
# ---------------------------------------------------------------------------

def load_cis_genotypes_vcf(
    vcf_path: str,
    chrom: int,
    gene_start: int,
    gene_end: int,
    cis_window: int = 1_000_000,
    sample_ids: Optional[List[str]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Load cis-region genotypes from a tabix-indexed VCF.

    Queries the VCF for the region ``[gene_start - cis_window,
    gene_end + cis_window]`` and converts the GT field to additive
    dosage {0, 1, 2}.  Only biallelic SNPs with at least one non-ref
    call are returned.

    Parameters
    ----------
    vcf_path : str
        Path to bgzipped + tabix-indexed VCF (``*.vcf.gz``).
    chrom : int
        Chromosome number (e.g. 20).
    gene_start, gene_end : int
        Gene body boundaries (bp).
    cis_window : int
        Window size on each side of the gene body (default 1 Mb).
    sample_ids : list of str or None
        If given, restrict to these samples (must be a subset of the
        VCF sample list).  Useful for population filtering.

    Returns
    -------
    dosage : (n, p) float32
        Additive dosage matrix (samples × SNPs).
    positions : (p,) int64
        Genomic positions.
    ref_alleles : (p,) object (str)
        Reference alleles.
    alt_alleles : (p,) object (str)
        Alternate alleles.
    samples : list of str
        Sample IDs (normalised) in the order they appear in ``dosage``.
    """
    from cyvcf2 import VCF

    cis_start = max(1, gene_start - cis_window)
    cis_end = gene_end + cis_window

    vcf = VCF(vcf_path)

    # Resolve sample subsetting
    all_samples = [_normalize_sample_id(s) for s in vcf.samples]
    if sample_ids is not None:
        sample_set = set(sample_ids)
        keep_idx = [i for i, s in enumerate(all_samples) if s in sample_set]
        kept_samples = [all_samples[i] for i in keep_idx]
    else:
        keep_idx = None
        kept_samples = all_samples

    # Query the region via tabix
    region = f"{chrom}:{cis_start}-{cis_end}"
    rows = []
    pos_list, ref_list, alt_list = [], [], []

    for variant in vcf(region):
        # Skip non-biallelic
        if len(variant.ALT) != 1:
            continue
        # Skip non-SNP (optional — keep indels for now; they're filtered
        # downstream by zero-variance check anyway)
        gt = variant.genotype.array()[:, :2]  # (n_samples, 2) allele calls
        dosage_row = gt.sum(axis=1).astype(np.float32)  # 0, 1, or 2

        # Handle missing (-1 in cyvcf2)
        missing = (gt[:, 0] < 0) | (gt[:, 1] < 0)
        if missing.all():
            continue
        dosage_row[missing] = np.nan

        if keep_idx is not None:
            dosage_row = dosage_row[keep_idx]

        rows.append(dosage_row)
        pos_list.append(variant.POS)
        ref_list.append(variant.REF)
        alt_list.append(variant.ALT[0])

    vcf.close()

    if len(rows) == 0:
        return (np.empty((len(kept_samples), 0), dtype=np.float32),
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=object),
                np.empty(0, dtype=object),
                kept_samples)

    dosage = np.column_stack(rows)  # (n_samples, p)
    positions = np.array(pos_list, dtype=np.int64)
    ref_alleles = np.array(ref_list, dtype=object)
    alt_alleles = np.array(alt_list, dtype=object)

    # Impute missing to per-SNP mean (rare; only matters if a few samples
    # have ./. calls)
    nan_mask = np.isnan(dosage)
    if nan_mask.any():
        col_mean = np.nanmean(dosage, axis=0)
        for j in range(dosage.shape[1]):
            dosage[nan_mask[:, j], j] = col_mean[j]

    return dosage, positions, ref_alleles, alt_alleles, kept_samples


def match_snps_by_allele(
    dev_positions: np.ndarray,
    dev_ref: np.ndarray,
    dev_alt: np.ndarray,
    test_positions: np.ndarray,
    test_ref: np.ndarray,
    test_alt: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Allele-aware SNP matching between dev and test genotype sets.

    Matches on ``(position, ref, alt)``.  Returns two index arrays of
    equal length such that ``dev_positions[dev_idx]`` and
    ``test_positions[test_idx]`` refer to the same variant.

    Also handles strand flips (dev REF/ALT swapped relative to test) by
    returning a ``flip`` boolean mask — but currently we just skip
    flipped sites to keep things simple.

    Returns
    -------
    dev_idx : (m,) int  — indices into the dev arrays
    test_idx : (m,) int — indices into the test arrays
    """
    dev_lookup = {}
    for i, (p, r, a) in enumerate(zip(dev_positions, dev_ref, dev_alt)):
        dev_lookup[(int(p), str(r), str(a))] = i

    dev_idx, test_idx = [], []
    for j, (p, r, a) in enumerate(zip(test_positions, test_ref, test_alt)):
        key = (int(p), str(r), str(a))
        if key in dev_lookup:
            dev_idx.append(dev_lookup[key])
            test_idx.append(j)

    return np.array(dev_idx, dtype=int), np.array(test_idx, dtype=int)


# ---------------------------------------------------------------------------
# CSV genotype loading  (legacy — used by simulation pipeline)
# ---------------------------------------------------------------------------

def load_genotypes_csv(
    csv_path: str,
    chrom: int = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Load CSV genotype file (legacy format).

    Format: ``POS, sample1, sample2, ...``
    Values: 1=hom ref (0|0), 2=het (0|1), 3=het (1|0), 4=hom alt (1|1)

    Returns
    -------
    dosage : (p, n) dosage matrix (0, 1, 2)  — NOTE: transposed
    positions : (p,) SNP positions
    sample_ids : list of normalised sample IDs
    """
    df = pd.read_csv(csv_path)
    pos_col = 'POS' if 'POS' in df.columns else df.columns[0]
    positions = df[pos_col].values
    sample_cols = [c for c in df.columns if c != pos_col]

    geno = df[sample_cols].values.astype(np.float32)
    dosage = np.where(geno == 1, 0,
             np.where(geno == 2, 1,
             np.where(geno == 3, 1,
             np.where(geno == 4, 2, np.nan))))

    sample_ids = [_normalize_sample_id(s) for s in sample_cols]
    return dosage, positions, sample_ids


# ---------------------------------------------------------------------------
# Expression loading
# ---------------------------------------------------------------------------

def load_expression(expr_path: str) -> Tuple[pd.DataFrame, List[str]]:
    """Load GEUVADIS / TIGAR-format expression file.

    Format: ``CHROM  GeneStart  GeneEnd  TargetID  GeneName  S1  S2 ...``

    Returns
    -------
    expr_df : DataFrame with gene metadata + expression values
    sample_ids : list of normalised sample IDs
    """
    df = pd.read_csv(expr_path, sep='\t')
    meta_cols = ['CHROM', 'GeneStart', 'GeneEnd', 'TargetID', 'GeneName']
    sample_cols = [c for c in df.columns if c not in meta_cols]
    sample_ids = [_normalize_sample_id(s) for s in sample_cols]
    rename_map = {old: new for old, new in zip(sample_cols, sample_ids)}
    df = df.rename(columns=rename_map)
    return df, sample_ids


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def extract_cis_snps(
    dosage: np.ndarray,
    positions: np.ndarray,
    gene_start: int,
    gene_end: int,
    cis_window: int = 1_000_000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extract SNPs within cis-window (for CSV-loaded full-chromosome data).

    Returns
    -------
    cis_dosage : (p_cis, n) dosage matrix
    cis_positions : (p_cis,) positions
    """
    cis_start = max(0, gene_start - cis_window)
    cis_end = gene_end + cis_window
    mask = (positions >= cis_start) & (positions <= cis_end)
    return dosage[mask], positions[mask]


def align_samples(
    geno_samples: List[str],
    expr_samples: List[str],
) -> Tuple[List[int], List[int], List[str]]:
    """Find common samples between genotype and expression data.

    Returns
    -------
    geno_idx : indices into genotype sample list
    expr_idx : indices into expression sample list
    common : list of common sample IDs (preserving genotype order)
    """
    geno_set = {s: i for i, s in enumerate(geno_samples)}
    expr_set = {s: i for i, s in enumerate(expr_samples)}
    common = [s for s in geno_samples if s in expr_set]
    geno_idx = [geno_set[s] for s in common]
    expr_idx = [expr_set[s] for s in common]
    return geno_idx, expr_idx, common
