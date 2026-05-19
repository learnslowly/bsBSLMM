#!/bin/bash
# Submit the genome-wide pipeline (PIPELINE.md §5.2): per-chromosome
# prep → 5 methods (BSLMM, bsBSLMM-block-only, bsBSLMM, LASSO, BLUP).
#
# Idempotent: skips chromosomes whose data/real_G/chr${CHR}/.done file already
# exists, and lets lbatch chain methods to prep via --lbatch-afterok=lb:gXXX.
#
# Usage:
#   bash scripts/submit_genome_wide.sh                # all 22 autosomes
#   bash scripts/submit_genome_wide.sh --chrs "1 5 6 19 20"   # panel only
#
# Output: prints the lb:gXXX group ids (also appended to /tmp/genome_wide_groups.txt).

set -euo pipefail
cd "$(dirname "$0")/.."

# Source cluster credentials (SBATCH_PARTITION, SBATCH_ACCOUNT) so a replicator
# on a different cluster only needs to edit config/cluster.env once. SLURM honors
# SBATCH_* env vars as overrides for the corresponding #SBATCH directives baked
# into job/*.batch. Path env vars (PROJECT_ROOT etc.) come from ~/bsBSLMM.env if
# the user has sourced it; otherwise the defaults baked into each batch apply.
if [ -f config/cluster.env ]; then
    # shellcheck disable=SC1091
    source config/cluster.env
fi

CHRS="1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22"
while [ $# -gt 0 ]; do
    case "$1" in
        --chrs) CHRS="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

GROUPS_FILE="${GROUPS_FILE:-/tmp/genome_wide_groups.txt}"
> "${GROUPS_FILE}"

submit() {
    "$@" 2>&1 | grep -oE 'lb:g[0-9]+' | tail -n 1
}

for CHR in ${CHRS}; do
    echo "=== chr${CHR} ==="

    # Data prep — skip if already done, otherwise submit and chain methods after.
    DEP=""
    if [ -f "data/real_G/chr${CHR}/.done" ] || \
       ls "data/real_G/chr${CHR}/"*"/gene_data.npz" >/dev/null 2>&1; then
        echo "  prep already done"
    else
        PREP_ID=$(submit lbatch --parsable --export=ALL,CHR=${CHR} job/01_prepare_real_G.batch)
        if [ -z "${PREP_ID}" ]; then
            echo "  prep submission failed; skipping chr${CHR}"
            continue
        fi
        DEP="--lbatch-afterok=${PREP_ID}"
        echo "  prep: ${PREP_ID}"
        echo "chr${CHR} prep ${PREP_ID}" >> "${GROUPS_FILE}"
    fi

    # bsBSLMM (canonical production model)
    GID=$(submit lbatch --parsable --array=1-100 ${DEP} \
        --export=ALL,CHR=${CHR},GENES_PER_TASK=30,N_JOBS=64 \
        job/bsbslmm_array.batch)
    echo "  bsBSLMM: ${GID}"
    echo "chr${CHR} bsbslmm ${GID}" >> "${GROUPS_FILE}"

    # bsBSLMM block-only ablation
    GID=$(submit lbatch --parsable --array=1-100 ${DEP} \
        --export=ALL,CHR=${CHR},GENES_PER_TASK=30,N_JOBS=64 \
        job/bsbslmm_block_only_array.batch)
    echo "  bsBSLMM block-only: ${GID}"
    echo "chr${CHR} bsbslmm_block_only ${GID}" >> "${GROUPS_FILE}"

    # BSLMM (matched-MCMC schedule)
    GID=$(submit lbatch --parsable --array=1-100 ${DEP} \
        --export=ALL,CHR=${CHR},N_BURN=2500,N_SAMPLE=2500 \
        job/02b_fit_bslmm_benchmark_G.batch)
    echo "  BSLMM: ${GID}"
    echo "chr${CHR} bslmm ${GID}" >> "${GROUPS_FILE}"

    # LASSO
    GID=$(submit lbatch --parsable --array=1-50 ${DEP} \
        --export=ALL,CHR=${CHR} job/02c_fit_lasso_benchmark_G.batch)
    echo "  LASSO: ${GID}"
    echo "chr${CHR} lasso ${GID}" >> "${GROUPS_FILE}"

    # BLUP
    GID=$(submit lbatch --parsable --array=1-50 ${DEP} \
        --export=ALL,CHR=${CHR} job/02d_fit_blup_benchmark_G.batch)
    echo "  BLUP: ${GID}"
    echo "chr${CHR} blup ${GID}" >> "${GROUPS_FILE}"
done

echo
echo "=== Submitted. Group ids saved to ${GROUPS_FILE} ==="
echo "Monitor: lbatch status --groups <id> (per-group)"
echo "After all groups drain, run finalize_chr per chr:"
echo "  for CHR in \$(seq 1 22); do lbatch --export=ALL,CHR=\${CHR} job/bsbslmm_finalize_chr.batch; done"
echo "  for CHR in \$(seq 1 22); do lbatch --export=ALL,CHR=\${CHR},PREFIX=bsbslmm_block_only job/bsbslmm_finalize_chr.batch; done"
