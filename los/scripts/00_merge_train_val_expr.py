#!/usr/bin/env python3
"""Merge LOS train + val expression files into a single train+val pool.

The LOS pipeline produces separate train/val/test expression splits per
chromosome per population.  Per the LOS application plan v3, we pool train+val
as the bsBSLMM/BSLMM training set (val is not used for hyperparameter tuning
in our pipeline).  This script writes one merged file per (chr, pop) into

    bsBSLMM/los/data/expr_trainval/LOS_chr{N}_{POP}_trainval_gene_exp_peer_adjusted.txt

Idempotent: skips outputs that already exist with non-zero size.

Run once before submitting prepare jobs:
    python los/scripts/00_merge_train_val_expr.py --pop CA --chrs 1-22
"""
import argparse
import os
import sys

import pandas as pd

LOS_EXPR = '/path/to/data/LOS_mRNA/split'
META_COLS = ['CHROM', 'GeneStart', 'GeneEnd', 'TargetID', 'GeneName']


def parse_chrs(spec):
    out = []
    for tok in spec.split(','):
        tok = tok.strip()
        if '-' in tok:
            a, b = tok.split('-')
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(tok))
    return out


def merge_one(chrom, pop, out_dir):
    fn_train = f'{LOS_EXPR}/LOS_{pop}/LOS_chr{chrom}_{pop}_train_gene_exp_peer_adjusted.txt'
    fn_val = f'{LOS_EXPR}/LOS_{pop}/LOS_chr{chrom}_{pop}_val_gene_exp_peer_adjusted.txt'
    out_path = f'{out_dir}/LOS_chr{chrom}_{pop}_trainval_gene_exp_peer_adjusted.txt'

    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        print(f'  chr{chrom} {pop}: SKIP (exists)', flush=True)
        return

    if not os.path.exists(fn_train):
        print(f'  chr{chrom} {pop}: SKIP (no train file)', flush=True)
        return

    df_train = pd.read_csv(fn_train, sep='\t')
    if os.path.exists(fn_val):
        df_val = pd.read_csv(fn_val, sep='\t')
        # Inner-join on metadata columns; concatenate sample columns.
        train_samples = [c for c in df_train.columns if c not in META_COLS]
        val_samples = [c for c in df_val.columns if c not in META_COLS]
        overlap = set(train_samples) & set(val_samples)
        if overlap:
            print(f'  chr{chrom} {pop}: WARNING — {len(overlap)} sample IDs overlap '
                  f'between train and val; keeping train values', flush=True)
            val_samples = [s for s in val_samples if s not in overlap]
        df_merged = df_train.merge(
            df_val[META_COLS + val_samples], on=META_COLS, how='inner'
        )
        n_train = len(train_samples)
        n_val = len(val_samples)
        n_genes = len(df_merged)
        print(f'  chr{chrom} {pop}: train={n_train} + val={n_val} = {n_train + n_val} '
              f'samples × {n_genes} genes', flush=True)
    else:
        df_merged = df_train
        n_train = len(df_train.columns) - len(META_COLS)
        print(f'  chr{chrom} {pop}: train={n_train} samples × {len(df_merged)} genes '
              f'(no val file; using train only)', flush=True)

    df_merged.to_csv(out_path, sep='\t', index=False)
    print(f'  → {out_path}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pop', required=True, choices=['CA', 'AA', 'ALL'])
    ap.add_argument('--chrs', default='1-22',
                    help='Chromosome spec, e.g. "1-22", "1,5,20", "20"')
    ap.add_argument('--out_dir',
                    default='/path/to/bsBSLMM/los/data/expr_trainval')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    chrs = parse_chrs(args.chrs)
    print(f'Merging LOS train+val expression: pop={args.pop} chrs={chrs}', flush=True)
    for chrom in chrs:
        merge_one(chrom, args.pop, args.out_dir)
    print('Done.', flush=True)


if __name__ == '__main__':
    main()
