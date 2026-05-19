#!/bin/bash
# scripts/build_native.sh — build the optional native C++ block-sweep
# kernel (bsbslmm/_native_mcmc.cpython-<py>-<arch>.so) via CMake + vendored
# pybind11.
#
# Usage:
#   bash scripts/build_native.sh             # wraps the compile in sbatch
#   bash scripts/build_native.sh --local     # runs in-place (compute node
#                                            # or local dev box only)
#
# The script:
#   1. Vendors pybind11 to extern/pybind11 if missing (git clone, ~5 MB).
#   2. Configures + builds with CMake into build/_native/.
#   3. Smoke-tests the resulting .so by importing it.
#
# Login-node policy: the default mode wraps the compile in sbatch so no
# C++ build runs on the login node. Use --local only when you are already
# on a compute node (`srun --pty` for an interactive session) or a
# personal workstation.

set -euo pipefail

REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
PYBIND11_DIR="${REPO_ROOT}/extern/pybind11"
BUILD_DIR="${REPO_ROOT}/build/_native"
LOG_DIR="${REPO_ROOT}/logs"

# --- Step 1: vendor pybind11 (cheap, can run on the login node) ---
if [[ ! -f "${PYBIND11_DIR}/CMakeLists.txt" ]]; then
    echo "[build_native] Vendoring pybind11 into ${PYBIND11_DIR}..."
    mkdir -p "$(dirname "${PYBIND11_DIR}")"
    git clone --branch stable --depth 1 \
        https://github.com/pybind/pybind11.git "${PYBIND11_DIR}"
fi

build_locally() {
    set -euo pipefail
    cd "${REPO_ROOT}"

    # conda's activate/deactivate hooks (e.g. deactivate-gxx_linux-64.sh)
    # reference variables like CONDA_BACKUP_CXX without defaults; that
    # aborts under `set -u`. Relax just for the activation.
    set +u
    source "${CONDA_ROOT:-/path/to/miniconda3}/etc/profile.d/conda.sh"
    conda activate "${CONDA_ENV:-bsbslmm_env}"
    set -u

    PYBIN="$(python -c 'import sys; print(sys.executable)')"
    echo "[build_native] Using Python: ${PYBIN}"
    echo "[build_native] CMake source: ${REPO_ROOT}/bsbslmm/_native"
    echo "[build_native] CMake build:  ${BUILD_DIR}"

    mkdir -p "${BUILD_DIR}"

    cmake -S "${REPO_ROOT}/bsbslmm/_native" -B "${BUILD_DIR}" \
        -DCMAKE_BUILD_TYPE=Release \
        -DPython_EXECUTABLE="${PYBIN}"

    cmake --build "${BUILD_DIR}" --parallel

    echo "[build_native] Verifying import..."
    python -c "from bsbslmm._native import HAS_NATIVE; \
               assert HAS_NATIVE, 'import failed after build'; \
               print('[build_native] HAS_NATIVE = True (OK)')"
}

case "${1:-}" in
    --local)
        build_locally
        ;;
    "")
        mkdir -p "${LOG_DIR}"
        # Source cluster credentials so SBATCH_PARTITION / SBATCH_ACCOUNT
        # propagate to the underlying sbatch call (matches the wrapper
        # convention in bin/sbatch_with_creds.sh).
        if [[ -f "${REPO_ROOT}/config/cluster.env" ]]; then
            # shellcheck source=/dev/null
            source "${REPO_ROOT}/config/cluster.env"
        fi
        echo "[build_native] Submitting build to SLURM (partition=${SBATCH_PARTITION:-default})..."
        sbatch \
            --job-name=build_native \
            --cpus-per-task=8 \
            --time=00:15:00 \
            --output="${LOG_DIR}/build_native_%j.out" \
            --error="${LOG_DIR}/build_native_%j.err" \
            --wrap="bash '${REPO_ROOT}/scripts/build_native.sh' --local"
        echo "[build_native] Watch logs at ${LOG_DIR}/build_native_<jid>.{out,err}"
        ;;
    *)
        echo "Unknown argument: $1" >&2
        echo "Usage: $0 [--local]" >&2
        exit 2
        ;;
esac
