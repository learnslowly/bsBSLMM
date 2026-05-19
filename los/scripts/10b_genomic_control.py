#!/usr/bin/env python3
"""LOS step 10b — apply genomic control to S-PrediXcan output.

The phi-based calibration overcorrected (λ_GC ~ 0.04 after calibration), so
we fall back to classical genomic control (Devlin & Roeder 1999):

    chi²_gc = chi²_uncalibrated / λ_GC
    z_gc    = z_uncalibrated / sqrt(λ_GC)
    p_gc    = 2 * Φ̄(|z_gc|)

This makes the final λ_GC = 1.0 by construction.

Input :  results/spredixcan_los_calibrated/los_{POP}_{METHOD}_morris_bmd.csv
         (these already have uncalibrated_zscore + uncalibrated_pvalue columns)
Output:  results/spredixcan_los_gc/los_{POP}_{METHOD}_morris_bmd.csv
         (z_gc, p_gc, plus original uncalibrated and phi-calibrated for trace)
"""
import os
import numpy as np
import pandas as pd
from scipy.stats import norm

PROJECT_ROOT = '/path/to/bsBSLMM'
SRC_DIR = f'{PROJECT_ROOT}/results/spredixcan_los_calibrated'
DST_DIR = f'{PROJECT_ROOT}/results/spredixcan_los_gc'


def main():
    os.makedirs(DST_DIR, exist_ok=True)
    print(f'{"pop_method":<18}  {"n":>6}  {"λ_uncal":>8}  {"λ_phicalib":>10}  {"λ_gc":>6}  {"hits_uncal":>10}  {"hits_gc":>8}')
    summary = []
    for pop in ('CA', 'AA'):
        for method in ('bsbslmm', 'bslmm'):
            src = f'{SRC_DIR}/los_{pop}_{method}_morris_bmd.csv'
            if not os.path.exists(src):
                continue
            df = pd.read_csv(src)
            n = len(df)

            # 1) λ_GC = median(z²) / 0.4549 (correct chi²₁ formula)
            z_unc = df['uncalibrated_zscore'].values
            z_phi = df['zscore'].values  # phi-calibrated z (after correct_inf_phi)
            lam_unc = float(np.nanmedian(z_unc**2) / 0.4549)
            lam_phi = float(np.nanmedian(z_phi**2) / 0.4549)

            # 2) Apply genomic control to uncalibrated z-scores
            z_gc = z_unc / np.sqrt(max(lam_unc, 1.0))
            p_gc = 2.0 * norm.sf(np.abs(z_gc))
            lam_gc = float(np.nanmedian(z_gc**2) / 0.4549)

            p_unc = df['uncalibrated_pvalue'].clip(lower=1e-300)
            hits_unc = int((p_unc < 0.05 / n).sum())
            hits_gc  = int((p_gc  < 0.05 / n).sum())

            # Output: keep canonical S-PrediXcan columns but replace zscore/pvalue
            #         with genomic-controlled versions; preserve uncalibrated + phi-calibrated
            out = df.copy()
            out = out.rename(columns={
                'zscore':            'zscore_phicalib',
                'pvalue':            'pvalue_phicalib',
            })
            out['zscore'] = z_gc
            out['pvalue'] = p_gc

            # Save
            cols = (['gene', 'gene_name', 'zscore', 'effect_size', 'pvalue',
                     'var_g', 'pred_perf_r2', 'pred_perf_pval', 'pred_perf_qval',
                     'n_snps_used', 'n_snps_in_cov', 'n_snps_in_model',
                     'best_gwas_p', 'largest_weight',
                     'zscore_phicalib', 'pvalue_phicalib',
                     'uncalibrated_zscore', 'uncalibrated_pvalue', 'phi'])
            cols = [c for c in cols if c in out.columns]
            out[cols].to_csv(f'{DST_DIR}/los_{pop}_{method}_morris_bmd.csv', index=False)

            print(f'{f"{pop}_{method}":<18}  {n:>6}  {lam_unc:>8.3f}  {lam_phi:>10.4f}  {lam_gc:>6.3f}  {hits_unc:>10}  {hits_gc:>8}')
            summary.append({'pop': pop, 'method': method, 'n': n,
                            'lambda_uncalib': lam_unc, 'lambda_phicalib': lam_phi,
                            'lambda_gc': lam_gc,
                            'hits_uncalib': hits_unc, 'hits_gc': hits_gc})

    pd.DataFrame(summary).to_csv(f'{DST_DIR}/calibration_summary.tsv',
                                 sep='\t', index=False)
    print(f'\n-> calibration_summary.tsv written')


if __name__ == '__main__':
    main()
