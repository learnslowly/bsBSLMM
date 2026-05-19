#!/bin/bash
# Submit the LOS genome-wide pipeline for one population (CA / AA / ALL):
# per-chromosome prep → bsBSLMM (chained after prep) + BSLMM (chained after prep).
#
# Idempotent: skips chromosomes whose data/los_${POP}/chr${CHR}/.done exists,
# and chains methods to prep via --lbatch-afterok=lb:gXXX.
#
# Usage:
#   bash los/scripts/submit_los_pop.sh --pop CA                          # all 22 autosomes
#   bash los/scripts/submit_los_pop.sh --pop CA --chrs "20 21 22"        # subset
#   bash los/scripts/submit_los_pop.sh --pop AA --chrs "20"              # AA chr20 only
#
# After all groups drain, run finalize per chromosome:
#   for CHR in $(seq 1 22); do lbatch --export=ALL,CHR=${CHR},POP=CA los/job/03_los_finalize_chr.batch; done
#
# Output: prints lb:gXXX group ids; appended to /tmp/los_${POP}_groups.txt.

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/bsBSLMM}"
cd "$PROJECT_ROOT"

if [ -f config/cluster.env ]; then
    # shellcheck disable=SC1091
    source config/cluster.env
fi

POP=""
CHRS="1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22"
SKIP_BSLMM=0
SKIP_BSBSLMM=0
while [ $# -gt 0 ]; do
    case "$1" in
        --pop) POP="$2"; shift 2 ;;
        --chrs) CHRS="$2"; shift 2 ;;
        --skip-bslmm) SKIP_BSLMM=1; shift ;;
        --skip-bsbslmm) SKIP_BSBSLMM=1; shift ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

if [ -z "$POP" ]; then
    echo "ERROR: --pop required (CA | AA | ALL)"; exit 1
fi

GROUPS_FILE="${GROUPS_FILE:-/tmp/los_${POP}_groups.txt}"
> "$GROUPS_FILE"

submit() {
    "$@" 2>&1 | grep -oE 'lb:g[0-9]+' | tail -n 1
}

# Step 0: ensure merged train+val expression files exist for the requested chrs.
# Fast (~seconds per chr), runs on the login node.
echo "=== Pre-step: merge train+val expression for pop=${POP} ==="
CHRS_CSV=$(echo "$CHRS" | tr ' ' ',')
python3 los/scripts/00_merge_train_val_expr.py --pop "$POP" --chrs "$CHRS_CSV"

for CHR in $CHRS; do
    echo "=== chr${CHR} pop=${POP} ==="

    DEP=""
    if [ -f "data/los_${POP}/chr${CHR}/.done" ] || \
       ls "data/los_${POP}/chr${CHR}/"*"/gene_data.npz" >/dev/null 2>&1; then
        echo "  prep already done"
    else
        PREP_ID=$(submit lbatch --parsable \
            --export=ALL,CHR=${CHR},POP=${POP} \
            los/job/01_prepare_los.batch)
        if [ -z "$PREP_ID" ]; then
            echo "  prep submission failed; skipping chr${CHR}"; continue
        fi
        DEP="--lbatch-afterok=${PREP_ID}"
        echo "  prep:    ${PREP_ID}"
        echo "chr${CHR} ${POP} prep ${PREP_ID}" >> "$GROUPS_FILE"
    fi

    BSBSLMM_GID=""
    if [ "$SKIP_BSBSLMM" -eq 0 ]; then
        BSBSLMM_GID=$(submit lbatch --parsable --array=1-100 ${DEP} \
            --export=ALL,CHR=${CHR},POP=${POP},GENES_PER_TASK=30,N_JOBS=64 \
            los/job/02a_los_bsbslmm_array.batch)
        echo "  bsBSLMM: ${BSBSLMM_GID}"
        echo "chr${CHR} ${POP} bsbslmm ${BSBSLMM_GID}" >> "$GROUPS_FILE"
    fi

    if [ "$SKIP_BSLMM" -eq 0 ]; then
        # BSLMM is self-finalizing (per-gene cv/fulldev/test JSONs); no step 03 needed.
        GID=$(submit lbatch --parsable --array=1-60 ${DEP} \
            --export=ALL,CHR=${CHR},POP=${POP},N_BURN=2500,N_SAMPLE=2500 \
            los/job/02b_los_bslmm_array.batch)
        echo "  BSLMM:   ${GID}"
        echo "chr${CHR} ${POP} bslmm ${GID}" >> "$GROUPS_FILE"
    fi

    # Step 03: finalize bsBSLMM (chunk merge + test inference + per-chr summary).
    if [ "$SKIP_BSBSLMM" -eq 0 ] && [ -n "$BSBSLMM_GID" ]; then
        FIN_GID=$(submit lbatch --parsable --lbatch-afterok=${BSBSLMM_GID} \
            --export=ALL,CHR=${CHR},POP=${POP},PREFIX=bsbslmm \
            los/job/03_los_finalize_chr.batch)
        echo "  finalize: ${FIN_GID}"
        echo "chr${CHR} ${POP} finalize ${FIN_GID}" >> "$GROUPS_FILE"
    fi
done

echo
echo "=== Submitted. Group ids saved to ${GROUPS_FILE} ==="
echo "Monitor: lbatch status; tail -f ${GROUPS_FILE}"
echo "Step 03 finalize is auto-chained after each bsBSLMM array group."
echo "BSLMM is self-finalizing; no step 03 needed."
