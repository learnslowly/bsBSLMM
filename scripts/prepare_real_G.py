#!/usr/bin/env python3
"""
Stage 1 (real data) — Prepare per-gene bsBSLMM input from VCF + expression.

For each gene on the requested chromosome:
  1. Query the tabix-indexed VCF for the cis-window around the gene
  2. Align genotype samples with expression samples
  3. Standardize X and y, drop constant SNP columns
  4. Save to data/real_G/chr{N}/{gene_id}/ as gene_data.npz + gene_info.json

Directory layout:
    data/real_G/
        chr1/
            ENSG.../gene_data.npz, gene_info.json, .done
            ENSG.../...
        chr2/...
        gene_list_chr1.txt
        gene_list_chr2.txt

Each worker independently opens the VCF and queries its gene's cis
region via tabix — no full-chromosome load required.  This makes the
script genome-wide scalable: memory is O(cis-window) per worker, not
O(chromosome).

Usage (single chromosome; $DATA_DIR per README §1, also exposed via
``bsbslmm.paths.kgp_vcf`` / ``geuvadis_expr_train``):
    python scripts/prepare_real_G.py \
        --vcf       "$DATA_DIR/1KGP/split/1KGP_chr20_ALL_train.vcf.gz" \
        --vcf_val   "$DATA_DIR/1KGP/split/1KGP_chr20_ALL_val.vcf.gz" \
        --expr_file "$DATA_DIR/GEUVADIS/split/EUR/GEUVADIS_chr20_EUR_train_gene_exp_peer_adjusted.txt" \
        --output_dir data/real_G \
        --chr 20
"""

# Pin BLAS BEFORE numpy.
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('NUMEXPR_NUM_THREADS', '1')
os.environ.setdefault('BLIS_NUM_THREADS', '1')

import argparse
import json
import sys
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bsbslmm.data import (
    load_cis_genotypes_vcf, load_expression, align_samples,
)
from bsbslmm.blocks import compute_ld_matrix, partition_blocks

META_COLS = {'CHROM', 'GeneStart', 'GeneEnd', 'TargetID', 'GeneName'}


def _load_gtf_strand(gtf_path):
    """Parse a GENCODE/Ensembl GTF and return ``{ENSG_base: ('+' or '-')}``.

    Only ``feature_type == 'gene'`` rows are read. Keys are stripped of
    the trailing ``.<version>`` suffix so the lookup is robust across
    annotation releases.
    """
    import gzip
    opener = gzip.open if gtf_path.endswith('.gz') else open
    out = {}
    with opener(gtf_path, 'rt') as fh:
        for line in fh:
            if line.startswith('#'):
                continue
            parts = line.split('\t')
            if len(parts) < 9 or parts[2] != 'gene':
                continue
            strand = parts[6]
            if strand not in ('+', '-'):
                continue
            # Pull gene_id out of the attribute column
            attr = parts[8]
            gid = None
            for tok in attr.split(';'):
                tok = tok.strip()
                if tok.startswith('gene_id'):
                    gid = tok.split('"')[1] if '"' in tok else tok.split()[1]
                    break
            if gid:
                out[gid.split('.')[0]] = strand
    return out


def _process_gene(
    gene_id, gene_start, gene_end, chrom, gene_name, strand,
    expr_dict, expr_samples_ordered,
    vcf_paths, output_dir, cis_window,
):
    """Prepare bsBSLMM input for one gene.

    Each invocation independently opens the VCF(s) via tabix for the
    gene's cis window — no shared state needed.
    """
    gene_dir = os.path.join(output_dir, f'chr{chrom}', gene_id)
    if os.path.exists(os.path.join(gene_dir, '.done')):
        return f"{gene_id}: cached"

    try:
        # Load cis genotypes from each VCF and pool samples
        all_dosage = []     # list of (n_i, p) arrays
        all_samples = []    # list of sample-ID lists
        ref_alleles = alt_alleles = positions = None

        for vcf_path in vcf_paths:
            dos, pos, ref, alt, samps = load_cis_genotypes_vcf(
                vcf_path, chrom, gene_start, gene_end, cis_window,
            )
            if positions is None:
                positions, ref_alleles, alt_alleles = pos, ref, alt
            all_dosage.append(dos)
            all_samples.extend(samps)

        if positions is None or len(positions) == 0:
            return f"{gene_id}: no cis-SNPs in VCF"

        # Pool across VCFs (train + val)
        X_raw = np.vstack(all_dosage)  # (n_total, p)

        # Align genotype samples with expression samples
        expr_samples_with_data = [s for s in expr_samples_ordered
                                  if s in expr_dict]
        geno_idx, _, common = align_samples(all_samples, expr_samples_with_data)
        if len(common) < 50:
            return f"{gene_id}: only {len(common)} common samples"

        y = np.array([expr_dict[s] for s in common], dtype=np.float32)
        X = X_raw[geno_idx, :]  # (n, p)

        # Standardize, drop constant columns
        X = X - X.mean(axis=0)
        snp_std = X.std(axis=0)
        var_mask = snp_std > 1e-6
        X = X[:, var_mask] / (snp_std[var_mask] + 1e-8)
        positions = positions[var_mask]
        ref_alleles = ref_alleles[var_mask]
        alt_alleles = alt_alleles[var_mask]

        if y.std() < 1e-8:
            return f"{gene_id}: zero-variance expression"
        y = (y - y.mean()) / (y.std() + 1e-8)

        n, p = X.shape
        if p < 20:
            return f"{gene_id}: only {p} cis-SNPs"

        os.makedirs(gene_dir, exist_ok=True)
        np.savez_compressed(
            os.path.join(gene_dir, 'gene_data.npz'),
            X=X.astype(np.float32),
            y=y.astype(np.float32),
            positions=positions.astype(np.int64),
            ref=ref_alleles,
            alt=alt_alleles,
        )
        info = {
            'gene_id': gene_id,
            'gene_name': gene_name,
            'chrom': chrom,
            'gene_start': gene_start,
            'gene_end': gene_end,
            'n': int(n),
            'p': int(p),
            'samples': common,
        }
        if strand in ('+', '-'):
            info['strand'] = strand
            info['tss'] = gene_start if strand == '+' else gene_end
        # Optional enrichment: block/LD metadata
        try:
            R2 = compute_ld_matrix(X)
            blocks = partition_blocks(
                positions, R2,
                r2_thresh=0.1, max_block_size=200, min_block_size=5,
            )
            info['n_blocks'] = len(blocks)
            block_sizes = [len(b) for b in blocks]
            info['mean_block_size'] = float(np.mean(block_sizes))

            # Mean within-block |r| (average across blocks of mean |R_ij| for i!=j)
            R_abs = np.sqrt(np.clip(R2, 0, 1))  # |r| from r²
            within_lds = []
            for b_idx in blocks:
                if len(b_idx) < 2:
                    continue
                R_block = R_abs[np.ix_(b_idx, b_idx)]
                # Off-diagonal mean
                k = len(b_idx)
                off_diag_sum = R_block.sum() - np.trace(R_block)
                off_diag_mean = off_diag_sum / (k * (k - 1))
                within_lds.append(float(off_diag_mean))
            info['mean_within_block_ld'] = float(np.mean(within_lds)) if within_lds else 0.0

            # Mean overall |r| (subsample if p is large)
            if p <= 2000:
                overall_sum = R_abs.sum() - np.trace(R_abs)
                info['mean_overall_ld'] = float(overall_sum / (p * (p - 1)))
            else:
                # Subsample 2000 SNPs for efficiency
                rng = np.random.RandomState(42)
                idx_sub = rng.choice(p, 2000, replace=False)
                R_sub = R_abs[np.ix_(idx_sub, idx_sub)]
                sub_sum = R_sub.sum() - np.trace(R_sub)
                info['mean_overall_ld'] = float(sub_sum / (2000 * 1999))
        except Exception:
            pass  # Don't break the pipeline if enrichment fails

        with open(os.path.join(gene_dir, 'gene_info.json'), 'w') as f:
            json.dump(info, f, indent=2)
        open(os.path.join(gene_dir, '.done'), 'w').write('done\n')

        return f"{gene_id}: n={n}, p={p}"

    except Exception as e:
        return f"{gene_id}: error ({e})"


def _resolve_n_jobs(cli_value):
    if cli_value > 0:
        return cli_value
    env = os.environ.get('SLURM_CPUS_PER_TASK')
    if env:
        return max(1, int(env))
    return max(1, os.cpu_count() or 1)


def main():
    parser = argparse.ArgumentParser(
        description="Prepare real data for bsBSLMM (VCF-based)")
    parser.add_argument('--vcf', type=str, required=True,
                        help='Training VCF (tabix-indexed, ALL population)')
    parser.add_argument('--vcf_val', type=str, default=None,
                        help='Validation VCF (optional, pooled with train)')
    parser.add_argument('--expr_file', type=str, required=True,
                        help='Expression file (TIGAR format)')
    parser.add_argument('--output_dir', type=str, default='data/real_G')
    parser.add_argument('--chr', type=int, required=True,
                        help='Chromosome number to process')
    parser.add_argument('--cis_window', type=int, default=1_000_000)
    parser.add_argument('--n_jobs', type=int, default=0)
    parser.add_argument('--gtf', type=str, default=None,
                        help='Optional GENCODE/Ensembl GTF (plain or .gz). '
                             'If given, gene_info.json gets a strand-aware '
                             '"tss" field (gene_start for +, gene_end for −) '
                             'plus a "strand" field. Without this flag, '
                             'gene_info.json omits strand and downstream '
                             'runners fall back to the leftmost-coordinate '
                             'TSS for backward compatibility.')
    args = parser.parse_args()

    args.n_jobs = _resolve_n_jobs(args.n_jobs)
    os.makedirs(args.output_dir, exist_ok=True)

    # VCF paths (train, optionally + val)
    vcf_paths = [args.vcf]
    if args.vcf_val:
        vcf_paths.append(args.vcf_val)

    # Load expression (small, fast — kept in parent)
    print("Loading expression ...", flush=True)
    expr_df, expr_samples_master = load_expression(args.expr_file)
    chrom_str = str(args.chr).replace('chr', '')
    expr_df = expr_df[
        expr_df['CHROM'].astype(str).str.replace('chr', '') == chrom_str
    ]
    expr_df = expr_df.drop_duplicates('TargetID').reset_index(drop=True)
    print(f"  Expression: {len(expr_df)} chr{args.chr} genes × "
          f"{len(expr_samples_master)} samples", flush=True)

    if len(expr_df) == 0:
        print("No genes found for this chromosome.")
        return

    # Optional strand lookup keyed by ENSG (no version suffix).
    strand_lookup = {}
    if args.gtf:
        print(f"Loading strand from {args.gtf} ...", flush=True)
        strand_lookup = _load_gtf_strand(args.gtf)
        print(f"  {len(strand_lookup)} gene → strand entries", flush=True)

    # Build per-gene expression dicts in the parent so workers don't
    # need the DataFrame.
    gene_work = []
    for _, row in expr_df.iterrows():
        gene_id = row['TargetID']
        gene_start = int(row['GeneStart'])
        gene_end = int(row['GeneEnd'])
        gene_name = str(row.get('GeneName', gene_id))
        strand = strand_lookup.get(gene_id.split('.')[0], '')

        # Build {sample -> expr} dict for this gene
        expr_dict = {}
        for k in row.index:
            if k in META_COLS:
                continue
            v = row[k]
            if pd.isna(v):
                continue
            expr_dict[k] = float(v)

        gene_work.append((gene_id, gene_start, gene_end, gene_name, strand, expr_dict))

    # Create chromosome output directory
    chr_dir = os.path.join(args.output_dir, f'chr{args.chr}')
    os.makedirs(chr_dir, exist_ok=True)

    # Write per-chromosome gene list
    gene_list_file = os.path.join(args.output_dir, f'gene_list_chr{args.chr}.txt')
    gene_ids = [g[0] for g in gene_work]
    with open(gene_list_file, 'w') as f:
        f.write('\n'.join(gene_ids) + '\n')
    print(f"  Gene list: {len(gene_ids)} genes → {gene_list_file}",
          flush=True)

    print(f"  Processing {len(gene_work)} genes with n_jobs={args.n_jobs}",
          flush=True)

    # loky backend: each worker independently opens the VCF via tabix.
    # No shared data structures.
    statuses = Parallel(n_jobs=args.n_jobs, backend='loky', verbose=10)(
        delayed(_process_gene)(
            gid, gs, ge, args.chr, gn, strand,
            expr_dict, expr_samples_master,
            vcf_paths, args.output_dir, args.cis_window,
        )
        for (gid, gs, ge, gn, strand, expr_dict) in gene_work
    )

    n_ok = sum(1 for s in statuses if 'n=' in s or 'cached' in s)
    n_skip = len(statuses) - n_ok
    print(f"\nDone: {n_ok}/{len(statuses)} prepared, {n_skip} skipped",
          flush=True)


if __name__ == '__main__':
    main()
