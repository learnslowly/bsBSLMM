#!/bin/bash
# LOS step 10 — run S-PrediXcan for Morris BMD GWAS against LOS PredictDBs.
#
# Inputs:
#   - data/enrichment/morris2019_gwas_sumstats/Morris_BMD_b38.harmonized.txt.gz   (step 08)
#   - results/predictdb_los/los_{POP}_{METHOD}.db                                  (step 09)
#   - results/predictdb_los/los_{POP}_{METHOD}.txt.gz
#
# Output:
#   - results/spredixcan_los/los_{POP}_{METHOD}_morris_bmd.csv
#
# Run via sbatch.

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/bsBSLMM}"
METAXCAN_DIR="${METAXCAN_DIR:-/path/to/MetaXcan/software}"
CONDA_ROOT="${CONDA_ROOT:-/path/to/miniconda3}"
CONDA_ENV="${CONDA_ENV_METAXCAN:-metaxcan}"

source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate ${CONDA_ROOT}/envs/${CONDA_ENV}

set -eo pipefail
cd ${PROJECT_ROOT}
export PYTHONUNBUFFERED=1

GWAS="${GWAS:-${PROJECT_ROOT}/data/enrichment/morris2019_gwas_sumstats/Morris_BMD_b38.canonical.txt.gz}"
OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/results/spredixcan_los_calibrated}"
PDB_DIR="${PDB_DIR:-${PROJECT_ROOT}/results/predictdb_los}"
mkdir -p "${OUT_DIR}"

# Morris 2019 BMD GWAS calibration parameters
GWAS_H2="${GWAS_H2:-0.42}"      # heel eBMD SNP h² from Morris 2019 (LD-score regression)
GWAS_N="${GWAS_N:-426824}"      # Morris 2019 effective sample size

for POP in CA AA; do
    for METHOD in bsbslmm bslmm; do
        DB="${PDB_DIR}/los_${POP}_${METHOD}.canon.db"
        COV="${PDB_DIR}/los_${POP}_${METHOD}.canon.txt.gz"
        OUT="${OUT_DIR}/los_${POP}_${METHOD}_morris_bmd.csv"
        if [ ! -s "${DB}" ] || [ ! -s "${COV}" ]; then
            echo "  skip: missing ${DB} or ${COV}"
            continue
        fi
        echo "[$(date)] S-PrediXcan pop=${POP} method=${METHOD} (gwas_h2=${GWAS_H2}, gwas_N=${GWAS_N})"
        python "${METAXCAN_DIR}/SPrediXcan.py" \
            --gwas_file "${GWAS}" \
            --snp_column panel_variant_id \
            --effect_allele_column effect_allele \
            --non_effect_allele_column non_effect_allele \
            --beta_column beta \
            --se_column standard_error \
            --pvalue_column pvalue \
            --model_db_path "${DB}" \
            --covariance "${COV}" \
            --gwas_h2 "${GWAS_H2}" \
            --gwas_N "${GWAS_N}" \
            --keep_non_rsid \
            --additional_output \
            --output_file "${OUT}" 2>&1 | tail -n 30
        echo "[$(date)] -> ${OUT}"
    done
done

echo "[$(date)] step 10 done"
