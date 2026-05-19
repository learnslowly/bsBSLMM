#!/bin/bash
# Submit TIGAR (Elastic Net + DPR) on LOS_AA and LOS_CA, all 22 autosomes,
# via lbatch. Mirrors the existing /path/to/TIGAR/{elasticnet,dpr}
# array batch templates, which already accept DATASET/CHR/POPULATION/
# GENOTYPE_DS/GENE_DS/EXPR_DATA_DIR/GENO_DATA_DIR/TOTAL_GENES as env vars.
#
# Usage:
#   bash los/scripts/submit_tigar_los.sh                                  # both pops, both methods, 22 chrs
#   bash los/scripts/submit_tigar_los.sh --pops AA --methods elastic_net  # subset
#   bash los/scripts/submit_tigar_los.sh --chrs "20 22" --methods dpr
#
# Outputs land under /path/to/TIGAR/results/{method}_LOS_{POP}_chr{CHR}/
# matching the GEUVADIS convention.
#
# Group IDs are appended to /tmp/tigar_los_groups.txt.

set -euo pipefail

POPS="AA CA"
METHODS="elastic_net dpr"
CHRS="1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22"

while [ $# -gt 0 ]; do
    case "$1" in
        --pops)    POPS="$2";    shift 2 ;;
        --methods) METHODS="$2"; shift 2 ;;
        --chrs)    CHRS="$2";    shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

TIGAR_DIR="/path/to/TIGAR"
EN_BATCH="${TIGAR_DIR}/elasticnet_arrays.batch"
DPR_BATCH="${TIGAR_DIR}/dpr_arrays.batch"

# GENES_PER_JOB matching the GEUVADIS pattern proved on /work/.../TIGAR/results.
# EN: 10 genes/job (default in EN batch); DPR: 120 genes/job (overrides EN default of 1)
EN_GENES_PER_JOB=10
DPR_GENES_PER_JOB=120
THREAD=30

GROUPS_FILE="${GROUPS_FILE:-/tmp/tigar_los_groups.txt}"
# Append (don't truncate) so multiple invocations preserve history.
touch "${GROUPS_FILE}"
echo "# submission run start $(date -Is)" >> "${GROUPS_FILE}"

submit() {
    "$@" 2>&1 | grep -oE 'lb:g[0-9]+' | tail -n 1
}

count_genes() {
    # peer-adjusted expr file has 1 header line; data rows = wc -l - 1
    local f="$1"
    local n
    n=$(wc -l < "${f}")
    echo $((n - 1))
}

for POP in ${POPS}; do
    EXPR_DIR="/path/to/data/LOS_mRNA/split/LOS_${POP}"
    GENO_DIR="/path/to/data/LOS/split"
    DATASET="LOS_${POP}"

    for METHOD in ${METHODS}; do
        case "${METHOD}" in
            elastic_net)
                BATCH="${EN_BATCH}"
                GPJ="${EN_GENES_PER_JOB}"
                ;;
            dpr)
                BATCH="${DPR_BATCH}"
                GPJ="${DPR_GENES_PER_JOB}"
                ;;
            *) echo "Unknown method: ${METHOD}"; exit 1 ;;
        esac

        for CHR in ${CHRS}; do
            EXPR_FILE="${EXPR_DIR}/LOS_chr${CHR}_${POP}_train_gene_exp_peer_adjusted.txt"
            GENO_FILE="${GENO_DIR}/LOS_chr${CHR}_${POP}_train.vcf.gz"
            SAMP_FILE="${EXPR_DIR}/${POP}_chr${CHR}_train_sampleID.txt"
            if [ ! -f "${EXPR_FILE}" ] || [ ! -f "${GENO_FILE}" ] || [ ! -f "${SAMP_FILE}" ]; then
                echo "[skip] missing inputs for ${POP} ${METHOD} chr${CHR}"
                continue
            fi
            TOTAL_GENES=$(count_genes "${EXPR_FILE}")
            # Array size = ceil(TOTAL_GENES / GENES_PER_JOB)
            ARRAY_SIZE=$(( (TOTAL_GENES + GPJ - 1) / GPJ ))
            # Array task ids are 0-indexed for both EN and DPR batches.
            ARRAY_SPEC="0-$((ARRAY_SIZE - 1))"

            EXPORTS="ALL,DATASET=${DATASET},CHR=${CHR},TOTAL_GENES=${TOTAL_GENES}"
            EXPORTS="${EXPORTS},POPULATION=${POP},GENO_POPULATION=${POP}"
            EXPORTS="${EXPORTS},GENOTYPE_DS=LOS,GENE_DS=LOS"
            EXPORTS="${EXPORTS},EXPR_DATA_DIR=${EXPR_DIR},GENO_DATA_DIR=${GENO_DIR}"
            EXPORTS="${EXPORTS},GENES_PER_JOB=${GPJ},THREAD=${THREAD}"

            echo "=== ${METHOD} ${POP} chr${CHR}: ${TOTAL_GENES} genes / ${GPJ} = ${ARRAY_SIZE} tasks ==="
            GID=$(submit lbatch --parsable --array=${ARRAY_SPEC} \
                --export=${EXPORTS} \
                ${BATCH})
            if [ -z "${GID}" ]; then
                echo "  submission FAILED"
                continue
            fi
            echo "  ${GID}"
            echo "${METHOD} ${POP} chr${CHR} ${TOTAL_GENES}g ${ARRAY_SIZE}t ${GID}" >> "${GROUPS_FILE}"
        done
    done
done

echo
echo "=== Submission complete. Groups saved to ${GROUPS_FILE} ==="
echo "Monitor: lbatch status"
echo "After all arrays drain, merge with: /path/to/TIGAR/02_merge_results.sh LOS_<POP> <method> <CHR>"
