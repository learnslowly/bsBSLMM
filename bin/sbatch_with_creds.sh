#!/bin/bash
# bin/sbatch_with_creds.sh — sbatch wrapper that sources cluster credentials
# from config/cluster.env before invoking sbatch.
#
# Usage:
#   bin/sbatch_with_creds.sh [sbatch flags] <batch-file> [batch args ...]
#
# This is the recommended way to submit jobs; it guarantees that SBATCH_PARTITION,
# SBATCH_ACCOUNT, and (if configured) SBATCH_MAIL_USER / SBATCH_MAIL_TYPE are
# in scope when sbatch parses the directives.
#
# Without this wrapper you must `source config/cluster.env` in your shell
# before running `sbatch` directly, otherwise the job will fail at submit
# time with "Invalid account or partition combination specified" or similar.

set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
CRED_FILE="${REPO_ROOT}/config/cluster.env"

if [[ ! -f "${CRED_FILE}" ]]; then
    echo "ERROR: ${CRED_FILE} not found" >&2
    exit 2
fi

# shellcheck source=/dev/null
source "${CRED_FILE}"

if [[ -z "${SBATCH_PARTITION:-}" ]]; then
    echo "ERROR: SBATCH_PARTITION not exported by ${CRED_FILE}" >&2
    exit 3
fi
if [[ -z "${SBATCH_ACCOUNT:-}" ]]; then
    echo "ERROR: SBATCH_ACCOUNT not exported by ${CRED_FILE}" >&2
    exit 3
fi

exec sbatch "$@"
