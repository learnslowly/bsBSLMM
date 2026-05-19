#!/bin/bash
# LOS step 11 wrapper — run Fisher enrichment for both pops.
#
# - Builds an ENSG→symbol mapping from the MASHR PredictDB extra table.
# - Generates a panel_long with `cohort` column (rename pop→cohort) and
#   gene_id replaced by HGNC symbol so it matches the BMD target gene-set
#   files (which are symbol-based).
# - Runs 11_enrichment.py for each cohort × target-set.

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/bsBSLMM}"
CONDA_ROOT="${CONDA_ROOT:-/path/to/miniconda3}"
CONDA_ENV="${CONDA_ENV:-bsbslmm_env}"

source ${CONDA_ROOT}/etc/profile.d/conda.sh
conda activate ${CONDA_ROOT}/envs/${CONDA_ENV}

set -eo pipefail
cd ${PROJECT_ROOT}
export PYTHONUNBUFFERED=1

OUT_DIR="${OUT_DIR:-${PROJECT_ROOT}/results/enrichment_los}"
mkdir -p "${OUT_DIR}"

# --- Step A: build ENSG→symbol map from MASHR PredictDB ---
MAP="${OUT_DIR}/ensg2symbol.tsv"
if [ ! -s "${MAP}" ]; then
    echo "[$(date)] Building ENSG→symbol map from MASHR Whole_Blood"
    mkdir -p /tmp/mashr_inspect
    if [ ! -f /tmp/mashr_inspect/eqtl/mashr/mashr_Whole_Blood.db ]; then
        tar -xf data/enrichment/predictdb_mashr_models/mashr_eqtl.tar \
            -C /tmp/mashr_inspect eqtl/mashr/mashr_Whole_Blood.db
    fi
    python -c "
import sqlite3
c = sqlite3.connect('/tmp/mashr_inspect/eqtl/mashr/mashr_Whole_Blood.db')
with open('${MAP}', 'w') as f:
    f.write('ensg\tsymbol\n')
    for r in c.execute('SELECT gene, genename FROM extra'):
        # strip version suffix
        ensg = r[0].split('.')[0]
        f.write(f'{ensg}\t{r[1]}\n')
"
    echo "  -> ${MAP} ($(wc -l < ${MAP}) lines)"
fi

# --- Step B: build a panel_long with cohort + symbol columns ---
PANEL_SRC="${PROJECT_ROOT}/results/analysis_panel_los/panel_long_all.csv"
PANEL_FMT="${OUT_DIR}/panel_long_symbol.csv"
python -c "
import pandas as pd
m = pd.read_csv('${MAP}', sep='\t')
m_map = dict(zip(m['ensg'], m['symbol']))
df = pd.read_csv('${PANEL_SRC}')
df['cohort'] = df['pop']
df['symbol'] = df['gene_id'].map(m_map)
out = df.dropna(subset=['symbol']).copy()
# keep gene_id as symbol so 11_enrichment.py's gene-set comparison works
out['gene_id'] = out['symbol']
out.to_csv('${PANEL_FMT}', index=False)
print(f'panel_long_symbol: {len(df)} -> {len(out)} mapped rows; '
      f'unique cohorts={out.cohort.unique().tolist()}, methods={out.method.unique().tolist()}')
"

# --- Step C: run enrichment for each cohort × target set ---
TARGET_ARGS=(
    "--target_set" "G_Morris-BMD=${PROJECT_ROOT}/data/enrichment/morris2019_supp_genes/G_Morris-BMD.txt"
    "--target_set" "G_BMD-TWAS-coloc=${PROJECT_ROOT}/data/enrichment/albarghouthi2022_twas_coloc/G_BMD-TWAS-coloc.txt"
    "--target_set" "G_BMD-TWAS-coloc-strict=${PROJECT_ROOT}/data/enrichment/albarghouthi2022_twas_coloc/G_BMD-TWAS-coloc_strict.txt"
    "--target_set" "G_LOS-SV-BMD-combined=${PROJECT_ROOT}/data/enrichment/su2024_los_sv_bmd/G_LOS-SV-BMD_combined.txt"
    "--target_set" "G_LOS-SV-BMD-sex-race=${PROJECT_ROOT}/data/enrichment/su2024_los_sv_bmd/G_LOS-SV-BMD_data2_sex_race.txt"
    "--target_set" "G_LOS-SV-BMD-regulatory=${PROJECT_ROOT}/data/enrichment/su2024_los_sv_bmd/G_LOS-SV-BMD_data4_regulatory.txt"
    "--target_set" "G_LOS-SV-TWAS=${PROJECT_ROOT}/data/enrichment/su2024_los_sv_bmd/G_LOS-SV-TWAS.txt"
)

for COHORT in CA AA; do
    for TR in "" "0.2"; do
        if [ -z "${TR}" ]; then
            GATE_TAG="cv_only"
            EXTRA=""
        else
            GATE_TAG="dual_t${TR}"
            EXTRA="--test_r_threshold ${TR}"
        fi
        OUT_SUB="${OUT_DIR}/${COHORT}_${GATE_TAG}"
        mkdir -p "${OUT_SUB}"
        echo "[$(date)] enrichment cohort=${COHORT} gate=${GATE_TAG}"
        python los/scripts/11_enrichment.py \
            --panel_long "${PANEL_FMT}" \
            --cohort "${COHORT}" \
            ${EXTRA} \
            --method_proposed bsBSLMM \
            --method_baseline BSLMM \
            --output_dir "${OUT_SUB}" \
            "${TARGET_ARGS[@]}"
    done
done

echo "[$(date)] step 11 done"
