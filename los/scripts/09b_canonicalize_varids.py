#!/usr/bin/env python3
"""Post-hoc canonicalize varIDs so Morris GWAS and LOS PredictDB join.

Convention: varID = chr{chrom}_{pos}_{A}_{B}_b38  where A<B alphabetically.
This is symmetric to allele ordering — both files agree on the same string.
S-PrediXcan still uses the ref_allele / eff_allele columns to apply the correct
effect-direction sign.

Inputs / outputs:
  - results/predictdb_los/los_{POP}_{METHOD}.db     -> .db (canonicalized)
  - results/predictdb_los/los_{POP}_{METHOD}.txt.gz -> .txt.gz (canonicalized)
  - data/enrichment/morris2019_gwas_sumstats/Morris_BMD_b38.harmonized.txt.gz
        -> data/enrichment/morris2019_gwas_sumstats/Morris_BMD_b38.canonical.txt.gz
"""
import gzip
import os
import shutil
import sqlite3
import sys

PROJECT_ROOT = '/path/to/bsBSLMM'


def canon(chrom, pos, a, b):
    """Return canonical varID string with alleles sorted alphabetically."""
    a, b = (a, b) if a <= b else (b, a)
    # ensure chr prefix
    chrom_s = chrom if str(chrom).startswith('chr') else f'chr{chrom}'
    return f'{chrom_s}_{pos}_{a}_{b}_b38'


def canon_predictdb(pop, method):
    src = f'{PROJECT_ROOT}/results/predictdb_los/los_{pop}_{method}.db'
    if not os.path.exists(src):
        print(f'  skip db: {src} missing')
        return
    dst = src.replace('.db', '.canon.db')
    shutil.copyfile(src, dst)
    db = sqlite3.connect(dst)

    # Update varIDs
    rows = db.execute('SELECT rowid, varID, ref_allele, eff_allele FROM weights').fetchall()
    upd = []
    for rid, vid, ref, alt in rows:
        parts = vid.split('_')
        if len(parts) < 5:
            continue
        chrom = parts[0]
        pos   = parts[1]
        new_vid = canon(chrom, pos, str(ref), str(alt))
        upd.append((new_vid, new_vid, rid))
    db.executemany('UPDATE weights SET varID=?, rsid=? WHERE rowid=?', upd)
    db.commit()
    db.close()
    print(f'  canonicalized {dst} ({len(upd)} weight rows updated)')


def canon_cov(pop, method):
    src = f'{PROJECT_ROOT}/results/predictdb_los/los_{pop}_{method}.txt.gz'
    if not os.path.exists(src):
        print(f'  skip cov: {src} missing')
        return
    dst = src.replace('.txt.gz', '.canon.txt.gz')

    def _canon_id(s):
        parts = s.split('_')
        if len(parts) < 5:
            return s
        chrom = parts[0]
        pos   = parts[1]
        a, b  = parts[2], parts[3]
        return canon(chrom, pos, a, b)

    n = 0
    with gzip.open(src, 'rt') as fin, gzip.open(dst, 'wt') as fout:
        header = fin.readline()
        fout.write(header)
        for ln in fin:
            tok = ln.rstrip('\n').split(' ')
            if len(tok) >= 4:
                tok[1] = _canon_id(tok[1])
                tok[2] = _canon_id(tok[2])
            fout.write(' '.join(tok) + '\n')
            n += 1
            if n % 5_000_000 == 0:
                print(f'    cov rows processed: {n:,}', flush=True)
    print(f'  canonicalized {dst} ({n:,} cov rows)')


def canon_morris():
    src = f'{PROJECT_ROOT}/data/enrichment/morris2019_gwas_sumstats/Morris_BMD_b38.harmonized.txt.gz'
    if not os.path.exists(src):
        print(f'  skip morris: {src} missing')
        return
    dst = src.replace('.harmonized.txt.gz', '.canonical.txt.gz')

    n = 0
    with gzip.open(src, 'rt') as fin, gzip.open(dst, 'wt') as fout:
        header = fin.readline().rstrip('\n')
        cols = header.split('\t')
        pv_idx = cols.index('panel_variant_id')
        chrom_idx = cols.index('chromosome')
        pos_idx = cols.index('position')
        ea_idx = cols.index('effect_allele')
        nea_idx = cols.index('non_effect_allele')
        fout.write(header + '\n')
        for ln in fin:
            tok = ln.rstrip('\n').split('\t')
            if len(tok) <= pv_idx:
                continue
            tok[pv_idx] = canon(tok[chrom_idx], tok[pos_idx],
                                tok[ea_idx], tok[nea_idx])
            fout.write('\t'.join(tok) + '\n')
            n += 1
            if n % 1_000_000 == 0:
                print(f'    morris rows: {n:,}', flush=True)
    print(f'  canonicalized {dst} ({n:,} rows)')


def main():
    for pop in ('CA', 'AA'):
        for method in ('bsbslmm', 'bslmm'):
            print(f'=== {pop} {method} ===', flush=True)
            canon_predictdb(pop, method)
            canon_cov(pop, method)
    print('=== Morris ===', flush=True)
    canon_morris()


if __name__ == '__main__':
    main()
