#!/bin/bash
# Submit LOS LASSO + BLUP baselines for a population across requested chromosomes.
# Mirrors los/scripts/submit_tarp_los_pop.sh but dispatches the baselines array.
#
# Usage:
#   bash los/scripts/submit_los_baselines.sh --pop CA                     # 22 chrs, both methods
#   bash los/scripts/submit_los_baselines.sh --pop AA --chrs "20 21 22"
#   bash los/scripts/submit_los_baselines.sh --pop CA --methods lasso     # one method only
#
# Output: appends submitted lb:gXXX group ids to /tmp/los_baselines_${POP}_groups.txt.

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/path/to/bsBSLMM}"
cd "$PROJECT_ROOT"

POP=""
CHRS="1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22"
METHODS="lasso blup"
GENES_PER_TASK=30
N_JOBS=16

while [ $# -gt 0 ]; do
    case "$1" in
        --pop) POP="$2"; shift 2 ;;
        --chrs) CHRS="$2"; shift 2 ;;
        --methods) METHODS="$2"; shift 2 ;;
        --genes-per-task) GENES_PER_TASK="$2"; shift 2 ;;
        --n-jobs) N_JOBS="$2"; shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

if [ -z "$POP" ]; then
    echo "ERROR: --pop required (CA | AA)"; exit 1
fi

BSBSLMM_ROOT="${BSBSLMM_ROOT:-$PROJECT_ROOT}"
GROUPS_FILE="${GROUPS_FILE:-/tmp/los_baselines_${POP}_groups.txt}"
> "$GROUPS_FILE"

submit() {
    "$@" 2>&1 | grep -oE 'lb:g[0-9]+' | tail -n 1
}

for METHOD in $METHODS; do
    for CHR in $CHRS; do
        GENE_LIST="${BSBSLMM_ROOT}/data/los_${POP}/gene_list_chr${CHR}.txt"
        if [ ! -f "$GENE_LIST" ]; then
            echo "[skip] chr${CHR} ${METHOD} pop=${POP}: missing $GENE_LIST"
            continue
        fi
        TOTAL_GENES=$(wc -l < "$GENE_LIST")
        N_TASKS=$(( (TOTAL_GENES + GENES_PER_TASK - 1) / GENES_PER_TASK ))
        [ $N_TASKS -lt 1 ] && N_TASKS=1
        END=$(( N_TASKS - 1 ))   # lbatch arrays are 0..end inclusive? -> we use 1..N below
        # Existing batch uses 1-based SLURM_ARRAY_TASK_ID semantics
        echo "=== chr${CHR} ${METHOD} pop=${POP}: ${TOTAL_GENES} genes / ${GENES_PER_TASK} per task = ${N_TASKS} array tasks ==="
        GID=$(submit lbatch \
            --export="CHR=${CHR},POP=${POP},METHOD=${METHOD},GENES_PER_TASK=${GENES_PER_TASK},N_JOBS=${N_JOBS}" \
            --array=1-${N_TASKS} \
            "${PROJECT_ROOT}/los/job/04_los_baselines_array.batch")
        if [ -z "$GID" ]; then
            echo "[warn] no lb:g id returned for chr${CHR} ${METHOD}"
        else
            echo "$GID chr${CHR} ${METHOD} ${N_TASKS} ${TOTAL_GENES}" | tee -a "$GROUPS_FILE"
        fi
    done
done

echo ""
echo "Submitted groups recorded in $GROUPS_FILE"
echo "Monitor with: lbatch status"
