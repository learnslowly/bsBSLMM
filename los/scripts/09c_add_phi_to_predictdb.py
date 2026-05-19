#!/usr/bin/env python3
"""LOS step 09c — compute per-gene phi and add to PredictDB extra table.

phi_g = w^T R w
       = Σ_i w_i² + 2 * Σ_{i<j} w_i w_j r_ij
where w is the gene's weight vector and R is the LD correlation among model
SNPs (from the cov file).

S-PrediXcan calibration formula:
    z_calib = z_uncalib / sqrt(1 + phi * N * h2)
Requires `phi` column in the model's `extra` table AND --gwas_h2/--gwas_N.

Updates the .canon.db SQLite extras in place (adds `phi` column).
"""
import gzip
import os
import sqlite3
import sys

PROJECT_ROOT = '/path/to/bsBSLMM'


def compute_phi(pop, method):
    db_path  = f'{PROJECT_ROOT}/results/predictdb_los/los_{pop}_{method}.canon.db'
    cov_path = f'{PROJECT_ROOT}/results/predictdb_los/los_{pop}_{method}.canon.txt.gz'
    if not os.path.exists(db_path) or not os.path.exists(cov_path):
        print(f'  skip {pop} {method}: missing inputs')
        return

    print(f'=== {pop} {method} ===', flush=True)

    # Load all weights: dict[gene][varID] = weight
    db = sqlite3.connect(db_path)
    weights = {}
    for gene, vid, w in db.execute('SELECT gene, varID, weight FROM weights'):
        weights.setdefault(gene, {})[vid] = float(w)
    print(f'  loaded weights for {len(weights)} genes', flush=True)

    # Stream cov file, accumulate phi_g for each gene
    phi = {g: 0.0 for g in weights}
    n_rows = 0
    with gzip.open(cov_path, 'rt') as f:
        next(f)  # header
        for ln in f:
            tok = ln.rstrip('\n').split(' ')
            if len(tok) < 4:
                continue
            gene, v1, v2, val = tok[0], tok[1], tok[2], float(tok[3])
            gw = weights.get(gene)
            if gw is None:
                continue
            w1 = gw.get(v1)
            w2 = gw.get(v2)
            if w1 is None or w2 is None:
                continue
            if v1 == v2:
                phi[gene] += w1 * w2 * val
            else:
                phi[gene] += 2.0 * w1 * w2 * val
            n_rows += 1
            if n_rows % 10_000_000 == 0:
                print(f'    processed {n_rows:,} cov rows', flush=True)
    print(f'  total cov rows used: {n_rows:,}', flush=True)

    # Summarise phi distribution
    import numpy as np
    pv = np.array(list(phi.values()))
    print(f'  phi distribution: min={pv.min():.3g} median={np.median(pv):.3g} max={pv.max():.3g} mean={pv.mean():.3g}')

    # Add phi column to extra table if not present
    cols = [r[1] for r in db.execute('PRAGMA table_info(extra)').fetchall()]
    if 'phi' not in cols:
        db.execute('ALTER TABLE extra ADD COLUMN phi REAL')
    # Update extras
    db.executemany('UPDATE extra SET phi=? WHERE gene=?',
                   [(float(p), g) for g, p in phi.items()])
    db.commit()
    db.close()
    print(f'  wrote phi to {db_path}', flush=True)


def main():
    for pop in ('CA', 'AA'):
        for method in ('bsbslmm', 'bslmm'):
            compute_phi(pop, method)


if __name__ == '__main__':
    main()
