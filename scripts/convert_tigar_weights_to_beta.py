#!/usr/bin/env python3
"""Convert TIGAR EN / DPR per-chromosome weight files into per-gene beta.npz
caches that match the layout used by every other method in this project.

TIGAR's eQTLweights.txt.gz is a sparse table:
  CHROM  POS  snpID  REF  ALT  TargetID  MAF  p_HWE  ES  [b  beta]

For SPrediXcan-style TWAS we need a dense beta vector aligned to each gene's
cis-SNP set (the same standardised matrix saved in
``data/real_G/chr{c}/{gid}/gene_data.npz``). We therefore:

  1. Read the TIGAR weight file for the requested chromosome & method.
  2. Group rows by TargetID (gene_id).
  3. For each gene with at least one TIGAR weight, load gene_data.npz to get
     positions/ref/alt, match TIGAR rows to gene-window SNPs by (pos, ref, alt),
     handle allele-flip cases (negate ES if alleles are swapped), and emit a
     dense beta vector with zeros for SNPs TIGAR did not select.
  4. Save ``beta``, ``positions``, ``ref``, ``alt`` to
     ``results/benchmark_G/{method}_fulldev/chr{c}/{gid}/beta.npz``.

After the per-gene beta.npz files exist, stage3 (biological_analysis_stage3.py)
can ingest TIGAR EN/DPR by adding them to its METHODS dict.
"""
import argparse
import gzip
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from bsbslmm.paths import tigar_results_root
from collections import defaultdict

import numpy as np


def load_tigar_weight_file(path):
    """Stream the TIGAR weight file and return dict: TargetID -> list of (pos, ref, alt, ES)."""
    by_gene = defaultdict(list)
    with gzip.open(path, 'rt') as f:
        header = f.readline().rstrip('\n').split('\t')
        col = {c: i for i, c in enumerate(header)}
        for ln in f:
            parts = ln.rstrip('\n').split('\t')
            if len(parts) < len(header):
                continue
            try:
                pos = int(parts[col['POS']])
                ref = parts[col['REF']].upper()
                alt = parts[col['ALT']].upper()
                tid = parts[col['TargetID']]
                es = float(parts[col['ES']])
            except (KeyError, ValueError):
                continue
            by_gene[tid].append((pos, ref, alt, es))
    return by_gene


def palindromic(a, b):
    return (a, b) in (('A', 'T'), ('T', 'A'), ('C', 'G'), ('G', 'C'))


def build_dense_beta(gene_npz_path, weight_rows):
    """Return (beta, positions, ref, alt, n_matched, n_skipped) aligned to the
    gene's cis-window SNP order. Zero where TIGAR did not score; skip palindromic
    or unmatched alleles silently."""
    g = np.load(gene_npz_path, allow_pickle=True)
    positions = np.asarray(g['positions']).astype(np.int64)
    ref = np.char.upper(np.asarray(g['ref']).astype('<U4'))
    alt = np.char.upper(np.asarray(g['alt']).astype('<U4'))
    p = len(positions)
    beta = np.zeros(p, dtype=np.float64)

    # Build position index: TIGAR rows can have duplicates if a gene has the
    # same SNP scored twice; keep the first.
    pos_idx = {}
    for i, ps in enumerate(positions):
        pos_idx.setdefault(int(ps), i)

    n_matched = 0
    n_skipped = 0
    for (pos, t_ref, t_alt, es) in weight_rows:
        i = pos_idx.get(pos)
        if i is None:
            n_skipped += 1
            continue
        # Allele matching
        g_ref = ref[i]
        g_alt = alt[i]
        if t_ref == g_ref and t_alt == g_alt:
            beta[i] += es
            n_matched += 1
        elif t_ref == g_alt and t_alt == g_ref:
            # Flip — TIGAR reports effect for the alternate allele relative to
            # its REF; if our gene_data has them swapped, negate.
            if not palindromic(g_ref, g_alt):
                beta[i] += -es
                n_matched += 1
            else:
                n_skipped += 1
        else:
            n_skipped += 1
    return beta, positions, ref, alt, n_matched, n_skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--chrom', type=int, required=True,
                    help='Chromosome number (1..22)')
    ap.add_argument('--method', choices=['tigar_en', 'tigar_dpr'], required=True)
    ap.add_argument('--tigar-results-dir', default=str(tigar_results_root()),
                    help='Path to TIGAR results root (default from $TIGAR_ROOT)')
    ap.add_argument('--gene-data-root', default='data/real_G',
                    help='Per-gene gene_data.npz root')
    ap.add_argument('--output-root', default='results/benchmark_G',
                    help='Per-method fulldev output root')
    args = ap.parse_args()

    if args.method == 'tigar_en':
        weight_path = (f'{args.tigar_results_dir}/elastic_net_GEUVADIS_EUR_chr{args.chrom}/'
                       f'CHR{args.chrom}_EN_eQTLweights.txt.gz')
        out_method_dir = 'tigar_en_fulldev'
    else:
        weight_path = (f'{args.tigar_results_dir}/dpr_GEUVADIS_EUR_chr{args.chrom}/'
                       f'CHR{args.chrom}_DPR_eQTLweights.txt.gz')
        out_method_dir = 'tigar_dpr_fulldev'

    if not os.path.exists(weight_path):
        sys.exit(f'Weight file not found: {weight_path}')

    print(f'Reading {weight_path}', flush=True)
    by_gene = load_tigar_weight_file(weight_path)
    print(f'  {len(by_gene)} genes have at least one TIGAR weight', flush=True)

    out_dir = f'{args.output_root}/{out_method_dir}/chr{args.chrom}'
    os.makedirs(out_dir, exist_ok=True)

    n_emitted = 0
    n_no_gene_data = 0
    n_no_match = 0
    total_matched = 0
    total_skipped = 0
    for gid, rows in by_gene.items():
        gene_npz = f'{args.gene_data_root}/chr{args.chrom}/{gid}/gene_data.npz'
        if not os.path.exists(gene_npz):
            n_no_gene_data += 1
            continue
        try:
            beta, positions, ref, alt, n_m, n_s = build_dense_beta(gene_npz, rows)
        except Exception as e:
            print(f'  [build fail] {gid}: {type(e).__name__}: {e}', flush=True)
            continue
        if n_m == 0:
            n_no_match += 1
            continue
        total_matched += n_m
        total_skipped += n_s
        gene_out = os.path.join(out_dir, gid)
        os.makedirs(gene_out, exist_ok=True)
        np.savez(os.path.join(gene_out, 'beta.npz'),
                 beta=beta, positions=positions, ref=ref, alt=alt)
        n_emitted += 1
        if n_emitted % 200 == 0:
            print(f'  emitted {n_emitted} beta.npz', flush=True)

    print(f'\nDone chr{args.chrom} {args.method}', flush=True)
    print(f'  emitted        : {n_emitted}', flush=True)
    print(f'  no gene_data   : {n_no_gene_data}', flush=True)
    print(f'  zero matches   : {n_no_match}', flush=True)
    print(f'  total matched  : {total_matched}', flush=True)
    print(f'  total skipped  : {total_skipped}', flush=True)


if __name__ == '__main__':
    main()
