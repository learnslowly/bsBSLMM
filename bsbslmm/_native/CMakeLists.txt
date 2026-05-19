cmake_minimum_required(VERSION 3.15)
project(bsbslmm_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Release|Debug|RelWithDebInfo" FORCE)
endif()

# --- Vendored pybind11 (cloned to <repo>/extern/pybind11) ---
# Header-only; ~5 MB; bootstrap with:
#   git clone --branch stable --depth 1 \
#       https://github.com/pybind/pybind11.git extern/pybind11
set(PYBIND11_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../extern/pybind11"
    CACHE PATH "Path to vendored pybind11 source tree")
if(NOT EXISTS "${PYBIND11_DIR}/CMakeLists.txt")
    message(FATAL_ERROR
        "pybind11 not found at ${PYBIND11_DIR}.\n"
        "Bootstrap with:\n"
        "  git clone --branch stable --depth 1 "
        "https://github.com/pybind/pybind11.git extern/pybind11\n"
        "or set -DPYBIND11_DIR=/path/to/pybind11 when configuring CMake.")
endif()
add_subdirectory(${PYBIND11_DIR} ${CMAKE_BINARY_DIR}/pybind11_build EXCLUDE_FROM_ALL)

# --- The extension module ---
pybind11_add_module(_native_mcmc native_mcmc.cpp)

target_compile_options(_native_mcmc PRIVATE
    -O3
    # -march=native bakes in the build host's instruction set (e.g. AVX-512
    # on Ice Lake, AVX2 on Haswell). The resulting .so is NOT portable
    # across heterogeneous nodes; rebuild on each target architecture or
    # set a portable baseline (e.g. -march=x86-64-v3 for AVX2) here.
    -march=native
    # -ffast-math + -fno-finite-math-only: aggressive FP reordering for the
    # dot-product hot loop, but with Inf/NaN semantics preserved
    # (logsumexp produces meaningful Inf). Validated against the Numba
    # reference at production schedule on chr20 — bit-aligned within 1 ULP.
    -ffast-math
    -fno-finite-math-only
    -Wall
    -Wextra
    -Wpedantic)

# Output the .so directly into bsbslmm/ alongside the .py files so that
# `from bsbslmm._native_mcmc import ...` resolves without an install step.
# Override at configure time with:
#   cmake ... -DCMAKE_LIBRARY_OUTPUT_DIRECTORY=/some/other/dir
if(NOT DEFINED CMAKE_LIBRARY_OUTPUT_DIRECTORY OR
   CMAKE_LIBRARY_OUTPUT_DIRECTORY STREQUAL "")
    set_target_properties(_native_mcmc PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/..")
endif()
