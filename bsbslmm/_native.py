"""
Optional native C++ block-sweep kernel.

The native extension lives at bsbslmm/_native_mcmc.cpython-<py>-<arch>.so
and is built via CMake + vendored pybind11. If the build is missing or
fails to import, HAS_NATIVE is False and bsbslmm_gibbs(use_native=True)
gracefully falls back to the Python/Numba path.

Build instructions: README.md "Optional: native C++ kernel".
"""

try:
    from ._native_mcmc import native_block_sweep_e13  # type: ignore
    HAS_NATIVE = True
except ImportError:
    native_block_sweep_e13 = None  # type: ignore[assignment]
    HAS_NATIVE = False

__all__ = ["HAS_NATIVE", "native_block_sweep_e13"]
