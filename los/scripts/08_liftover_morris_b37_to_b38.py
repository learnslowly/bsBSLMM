#!/usr/bin/env python3
"""Lift Morris 2019 BMD GWAS sumstats GRCh37 -> GRCh38 and harmonize for S-PrediXcan.

Input  (GRCh37): data/enrichment/morris2019_gwas_sumstats/Biobank2-British-Bmd-As-C-Gwas-SumStats.txt.gz
                 columns: SNPID RSID CHR BP EA NEA EAF INFO BETA SE P P.I P.NI N

Output (GRCh38): data/enrichment/morris2019_gwas_sumstats/Morris_BMD_b38.harmonized.txt.gz
                 columns:
                   panel_variant_id   = chr{c}_{pos38}_{NEA}_{EA}_b38
                   chromosome         = chr{c}
                   position           = pos38 (1-based GRCh38)
                   effect_allele      = EA
                   non_effect_allele  = NEA
                   frequency          = EAF
                   sample_size        = N
                   pvalue             = P
                   beta               = BETA
                   standard_error     = SE
                   zscore             = BETA/SE
                   rsid               = RSID
                   info               = INFO

Run via sbatch — never the login node.
"""
import argparse
import gzip
import os
import sys
import time
from pathlib import Path

import pandas as pd

DEFAULT_INPUT = ('/path/to/bsBSLMM/data/enrichment/'
                 'morris2019_gwas_sumstats/Biobank2-British-Bmd-As-C-Gwas-SumStats.txt.gz')
DEFAULT_OUTPUT = ('/path/to/bsBSLMM/data/enrichment/'
                  'morris2019_gwas_sumstats/Morris_BMD_b38.harmonized.txt.gz')
DEFAULT_CHAIN = ('/path/to/bsBSLMM/data/enrichment/'
                 'morris2019_gwas_sumstats/hg19ToHg38.over.chain.gz')
CHAIN_URL = 'https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz'

OUT_COLS = ['panel_variant_id', 'chromosome', 'position',
            'effect_allele', 'non_effect_allele',
            'frequency', 'sample_size', 'pvalue',
            'beta', 'standard_error', 'zscore',
            'rsid', 'info']


def ensure_chain(path: Path) -> Path:
    if path.exists():
        return path
    import urllib.request
    print(f'  downloading chain: {CHAIN_URL}')
    path.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(CHAIN_URL, path)
    print(f'  saved -> {path} ({path.stat().st_size/1e6:.1f} MB)')
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input',  default=DEFAULT_INPUT)
    ap.add_argument('--output', default=DEFAULT_OUTPUT)
    ap.add_argument('--chain',  default=DEFAULT_CHAIN)
    ap.add_argument('--chunksize', type=int, default=1_000_000)
    args = ap.parse_args()

    chain_path = ensure_chain(Path(args.chain))
    from pyliftover import LiftOver
    lo = LiftOver(str(chain_path))
    print(f'  loaded chain -> {chain_path.name}')

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    n_in = 0
    n_lifted = 0
    n_dropped_nolift = 0
    n_dropped_chrmismatch = 0
    n_dropped_alleles = 0
    t0 = time.time()
    first = True
    with gzip.open(args.input, 'rt') as fin, gzip.open(out_path, 'wt') as fout:
        # write header
        fout.write('\t'.join(OUT_COLS) + '\n')

        for chunk in pd.read_csv(fin, sep='\t', dtype=str,
                                 chunksize=args.chunksize, low_memory=False):
            n_in += len(chunk)
            chunk['CHR_str'] = chunk['CHR'].astype(str)
            chunk['BP_int'] = pd.to_numeric(chunk['BP'], errors='coerce').astype('Int64')

            # vectorized lift via per-row .convert_coordinate (pyliftover has no batch API)
            new_chrom = []
            new_pos = []
            for c, p in zip(chunk['CHR_str'].values, chunk['BP_int'].values):
                if pd.isna(p):
                    new_chrom.append(None); new_pos.append(None); continue
                # pyliftover uses 0-based; sumstats are 1-based
                hits = lo.convert_coordinate(f'chr{c}', int(p) - 1)
                if not hits:
                    new_chrom.append(None); new_pos.append(None); continue
                hc, hp, _strand, _score = hits[0]
                new_chrom.append(hc)
                new_pos.append(hp + 1)  # back to 1-based

            chunk['_chr38'] = new_chrom
            chunk['_pos38'] = new_pos

            n_dropped_nolift += chunk['_chr38'].isna().sum()
            chunk = chunk.dropna(subset=['_chr38', '_pos38']).copy()

            # require chr to stay on the same autosome (drop alt contigs / chr crossovers)
            chunk['_chr38'] = chunk['_chr38'].astype(str)
            keep_chr_mask = chunk['_chr38'].eq('chr' + chunk['CHR_str'])
            n_dropped_chrmismatch += (~keep_chr_mask).sum()
            chunk = chunk[keep_chr_mask].copy()

            # drop rows without proper EA/NEA
            ea_ok = chunk['EA'].notna() & chunk['NEA'].notna() & chunk['EA'].ne('') & chunk['NEA'].ne('')
            n_dropped_alleles += (~ea_ok).sum()
            chunk = chunk[ea_ok].copy()
            if chunk.empty:
                continue

            chunk['_pos38'] = chunk['_pos38'].astype(int)
            beta = pd.to_numeric(chunk['BETA'], errors='coerce')
            se = pd.to_numeric(chunk['SE'], errors='coerce')
            zscore = beta / se

            out = pd.DataFrame({
                'panel_variant_id': (chunk['_chr38'].str.replace('chr', '', regex=False)
                                     + '_' + chunk['_pos38'].astype(str)
                                     + '_' + chunk['NEA'] + '_' + chunk['EA'] + '_b38'),
                'chromosome': chunk['_chr38'],
                'position': chunk['_pos38'],
                'effect_allele': chunk['EA'],
                'non_effect_allele': chunk['NEA'],
                'frequency': pd.to_numeric(chunk['EAF'], errors='coerce'),
                'sample_size': pd.to_numeric(chunk['N'], errors='coerce').astype('Int64'),
                'pvalue': pd.to_numeric(chunk['P'], errors='coerce'),
                'beta': beta,
                'standard_error': se,
                'zscore': zscore,
                'rsid': chunk['RSID'],
                'info': pd.to_numeric(chunk['INFO'], errors='coerce'),
            })
            n_lifted += len(out)
            out.to_csv(fout, sep='\t', index=False, header=False, na_rep='NA',
                       float_format='%.6g')

            elapsed = time.time() - t0
            rate = n_in / max(elapsed, 1)
            print(f'  [+{elapsed/60:.1f}min] in={n_in:,} lifted={n_lifted:,} '
                  f'dropped(nolift={n_dropped_nolift:,} chrmismatch={n_dropped_chrmismatch:,} '
                  f'alleles={n_dropped_alleles:,}) rate={rate:.0f}/s', flush=True)

    print('=== Done ===')
    print(f'  input rows:      {n_in:,}')
    print(f'  lifted output:   {n_lifted:,}  ({n_lifted/n_in*100:.2f}%)')
    print(f'  dropped no-lift: {n_dropped_nolift:,}')
    print(f'  dropped chr mismatch: {n_dropped_chrmismatch:,}')
    print(f'  dropped allele NA:    {n_dropped_alleles:,}')
    print(f'  output:          {out_path}')


if __name__ == '__main__':
    main()
