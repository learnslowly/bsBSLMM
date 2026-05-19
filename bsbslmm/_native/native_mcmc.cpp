// bsBSLMM native MCMC kernel — pybind11 extension.
//
// Per-iteration block-Gibbs sweep for the annotation-informed bsBSLMM
// model (variant "_e13": per-SNP inclusion prior log π_{s,j} =
// α + β · a_j).
//
// This C++ implementation is the drop-in replacement for the Python
// block loop in bsbslmm/bsbslmm_mcmc.py (lines ~199-229) and the
// Numba kernels in bsbslmm/_mcmc_kernel.py
// (gibbs_scan_block_inplace_e13, block_marginal_z1_loglik_e13,
// force_block_zero).
//
// Conventions:
//   - X_rot is in Fortran (column-major) order. The orchestrator must
//     convert with np.asfortranarray(...) once outside the iteration
//     loop. Column j of X_rot is the contiguous n-element vector at
//     X_data + j * n.
//   - Block layout uses CSR: block_ptr (size B+1, monotonic) and
//     block_snp_idx (size sum_b k_b) replace List[np.ndarray].
//   - RNG draws are pre-generated in Python:
//       u_block    : shape (B,)               — block z-gate U(0,1)
//       u_gate     : shape (sum_b k_b,)       — per-SNP γ-gate U(0,1)
//       z_normal   : shape (sum_b k_b,)       — per-SNP slab N(0,1)
//     Offsets follow block_ptr; for block b the per-SNP slices are
//     [block_ptr[b], block_ptr[b+1]).
//   - r_rot is mutated in place; on entry it must equal
//       y_rot - X_rot_F @ beta - g_rot.
//
// See README.md "Optional: native C++ kernel" and PIPELINE.md §0 for
// build instructions.

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace py = pybind11;

namespace {

// Numerically-safe log(exp(a) + exp(b)) for two scalars.
inline double logaddexp_pair(double a, double b) noexcept {
    const double m = (a > b) ? a : b;
    return m + std::log(std::exp(a - m) + std::exp(b - m));
}

void native_block_sweep_e13(
    // X_rot_F is read-only; forcecast permits a one-shot copy to F-order
    // doubles if the caller did not pre-convert.
    py::array_t<double, py::array::f_style | py::array::forcecast> X_rot_F,
    // beta and r_rot are MUTATED; no forcecast — a silent copy here would
    // throw the mutations away. Wrong dtype/layout must fail loudly.
    py::array_t<double, py::array::c_style> beta,
    py::array_t<bool>   gamma,
    py::array_t<bool>   zeta,
    py::array_t<double, py::array::c_style> r_rot,
    // Read-only inputs; forcecast is fine.
    py::array_t<double, py::array::c_style | py::array::forcecast> xtx_diag,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> block_ptr,
    py::array_t<int64_t, py::array::c_style | py::array::forcecast> block_snp_idx,
    py::array_t<double, py::array::c_style | py::array::forcecast> log_pi_s,
    py::array_t<double, py::array::c_style | py::array::forcecast> log_one_minus_pi_s,
    double sigma2,
    double sigma_a2,
    double pi_block,
    py::array_t<double, py::array::c_style | py::array::forcecast> u_block,
    py::array_t<double, py::array::c_style | py::array::forcecast> u_gate,
    py::array_t<double, py::array::c_style | py::array::forcecast> z_normal)
{
    // --- Shape / dtype validation ---
    auto buf_X = X_rot_F.request();
    if (buf_X.ndim != 2) throw std::runtime_error("X_rot_F must be 2D");
    const py::ssize_t n = buf_X.shape[0];
    const py::ssize_t p = buf_X.shape[1];

    if (beta.shape(0)               != p) throw std::runtime_error("beta size != p");
    if (gamma.shape(0)              != p) throw std::runtime_error("gamma size != p");
    if (r_rot.shape(0)              != n) throw std::runtime_error("r_rot size != n");
    if (xtx_diag.shape(0)           != p) throw std::runtime_error("xtx_diag size != p");
    if (log_pi_s.shape(0)           != p) throw std::runtime_error("log_pi_s size != p");
    if (log_one_minus_pi_s.shape(0) != p) throw std::runtime_error("log_one_minus_pi_s size != p");

    const py::ssize_t B = zeta.shape(0);
    if (block_ptr.shape(0) != B + 1)
        throw std::runtime_error("block_ptr size must be B+1");
    if (u_block.shape(0) != B)
        throw std::runtime_error("u_block size != B");

    const int64_t total_k = block_ptr.data()[B];
    if (block_snp_idx.shape(0) != total_k)
        throw std::runtime_error("block_snp_idx size != block_ptr[B]");
    if (u_gate.shape(0) != total_k)
        throw std::runtime_error("u_gate size != block_ptr[B]");
    if (z_normal.shape(0) != total_k)
        throw std::runtime_error("z_normal size != block_ptr[B]");

    // --- CSR layout validation (cheap; protects the hot loop from
    // out-of-bounds memory access on malformed inputs) ---
    {
        const int64_t* bptr_chk = block_ptr.data();
        if (bptr_chk[0] != 0)
            throw std::runtime_error("block_ptr[0] must be 0");
        for (py::ssize_t b = 0; b < B; ++b) {
            if (bptr_chk[b + 1] < bptr_chk[b])
                throw std::runtime_error("block_ptr must be monotonic non-decreasing");
        }
        const int64_t* bidx_chk = block_snp_idx.data();
        for (int64_t i = 0; i < total_k; ++i) {
            if (bidx_chk[i] < 0 || bidx_chk[i] >= p)
                throw std::runtime_error("block_snp_idx entry out of range [0, p)");
        }
    }

    // --- Raw pointers (avoid pybind11 per-access overhead in the hot loop) ---
    const double* X_data       = static_cast<const double*>(buf_X.ptr);
    double*       beta_p       = beta.mutable_data();
    bool*         gamma_p      = gamma.mutable_data();
    bool*         zeta_p       = zeta.mutable_data();
    double*       r_p          = r_rot.mutable_data();
    const double* xtx_p        = xtx_diag.data();
    const int64_t* bptr        = block_ptr.data();
    const int64_t* bidx        = block_snp_idx.data();
    const double* lpi_p        = log_pi_s.data();
    const double* lom_p        = log_one_minus_pi_s.data();
    const double* ub_p         = u_block.data();
    const double* ug_p         = u_gate.data();
    const double* zn_p         = z_normal.data();

    // --- Sweep-constant precomputations ---
    const double log_2sigma2_sigma_a2 = std::log(sigma2 * sigma_a2);
    const double inv_sigma2           = 1.0 / sigma2;
    const double inv_sigma2_sigma_a2  = 1.0 / (sigma2 * sigma_a2);

    const double log_pi_blk =
        (pi_block > 1e-12) ? std::log(pi_block) : -1e6;
    const double log_one_minus_pi_blk =
        (pi_block < 1.0 - 1e-12) ? std::log1p(-pi_block) : -1e6;

    // Reusable per-block residual buffer (n doubles, allocated once)
    std::vector<double> r_minus_b(static_cast<size_t>(n));

    // --- Block loop ---
    for (py::ssize_t b = 0; b < B; ++b) {
        const int64_t off = bptr[b];
        const int64_t kb  = bptr[b + 1] - off;

        // 1. r_minus_b = r_rot + Σ_{j in block, γ_j=1} X[:, j] · β_j
        //    (i.e., undo this block's residual contribution)
        for (py::ssize_t i = 0; i < n; ++i) r_minus_b[i] = r_p[i];
        for (int64_t ji = 0; ji < kb; ++ji) {
            const int64_t j = bidx[off + ji];
            if (gamma_p[j]) {
                const double bj = beta_p[j];
                const double* Xj = X_data + j * n;
                for (py::ssize_t i = 0; i < n; ++i) r_minus_b[i] += Xj[i] * bj;
            }
        }

        // 2. log p(y | z_b = 0) = -0.5 ||r_minus_b||² / σ²
        double ssr_b = 0.0;
        for (py::ssize_t i = 0; i < n; ++i) ssr_b += r_minus_b[i] * r_minus_b[i];
        const double log_like_z0 = -0.5 * ssr_b * inv_sigma2;

        // 3. Δ = log p(y | z_b = 1) - log p(y | z_b = 0)
        //    via per-SNP marginal-over-γ Bayes factor (block_marginal_z1_loglik_e13)
        double inc = 0.0;
        for (int64_t ji = 0; ji < kb; ++ji) {
            const int64_t j = bidx[off + ji];
            const double* Xj = X_data + j * n;
            double xty = 0.0;
            for (py::ssize_t i = 0; i < n; ++i) xty += Xj[i] * r_minus_b[i];

            const double xtx = xtx_p[j];
            const double v_inv = xtx * inv_sigma2 + inv_sigma2_sigma_a2;
            const double v     = 1.0 / v_inv;
            const double mu    = v * xty * inv_sigma2;
            const double log_bf_j =
                0.5 * std::log(v) - 0.5 * log_2sigma2_sigma_a2
                + 0.5 * mu * mu / v;

            const double a = lom_p[j];
            const double bval = lpi_p[j] + log_bf_j;
            inc += logaddexp_pair(a, bval);
        }
        const double log_like_z1 = log_like_z0 + inc;

        // 4. z_b decision
        const double log_p_z1 = log_pi_blk + log_like_z1;
        const double log_p_z0 = log_one_minus_pi_blk + log_like_z0;
        const double log_norm = logaddexp_pair(log_p_z1, log_p_z0);
        const double p_z1     = std::exp(log_p_z1 - log_norm);
        const bool   new_z    = (ub_p[b] < p_z1);
        zeta_p[b] = new_z;

        if (new_z) {
            // 5a. Per-SNP Gibbs scan (gibbs_scan_block_inplace_e13)
            for (int64_t ji = 0; ji < kb; ++ji) {
                const int64_t j = bidx[off + ji];
                const double* Xj = X_data + j * n;

                // Add back current SNP j contribution to residual
                if (gamma_p[j]) {
                    const double bj = beta_p[j];
                    for (py::ssize_t i = 0; i < n; ++i) r_p[i] += Xj[i] * bj;
                    gamma_p[j] = false;
                    beta_p[j]  = 0.0;
                }

                double xty = 0.0;
                for (py::ssize_t i = 0; i < n; ++i) xty += Xj[i] * r_p[i];

                const double xtx = xtx_p[j];
                const double v_inv = xtx * inv_sigma2 + inv_sigma2_sigma_a2;
                const double v     = 1.0 / v_inv;
                const double mu    = v * xty * inv_sigma2;
                const double log_bf =
                    0.5 * std::log(v) - 0.5 * log_2sigma2_sigma_a2
                    + 0.5 * mu * mu / v;
                const double log_p1 = lpi_p[j] + log_bf;
                const double log_p0 = lom_p[j];
                const double lnorm2 = logaddexp_pair(log_p1, log_p0);
                const double p_in   = std::exp(log_p1 - lnorm2);

                if (ug_p[off + ji] < p_in) {
                    gamma_p[j]   = true;
                    const double new_b = mu + std::sqrt(v) * zn_p[off + ji];
                    beta_p[j]    = new_b;
                    for (py::ssize_t i = 0; i < n; ++i) r_p[i] -= Xj[i] * new_b;
                }
            }
        } else {
            // 5b. Block forced to zero (force_block_zero)
            for (int64_t ji = 0; ji < kb; ++ji) {
                const int64_t j = bidx[off + ji];
                if (gamma_p[j]) {
                    const double bj = beta_p[j];
                    const double* Xj = X_data + j * n;
                    for (py::ssize_t i = 0; i < n; ++i) r_p[i] += Xj[i] * bj;
                    gamma_p[j] = false;
                    beta_p[j]  = 0.0;
                }
            }
        }
    }
}

}  // namespace

PYBIND11_MODULE(_native_mcmc, m) {
    m.doc() = "bsBSLMM native MCMC kernel — annotation-informed (_e13) "
              "block-Gibbs sweep.";

    m.def("native_block_sweep_e13",
          &native_block_sweep_e13,
          py::arg("X_rot_F"),
          py::arg("beta"), py::arg("gamma"), py::arg("zeta"),
          py::arg("r_rot"),
          py::arg("xtx_diag"),
          py::arg("block_ptr"), py::arg("block_snp_idx"),
          py::arg("log_pi_s"), py::arg("log_one_minus_pi_s"),
          py::arg("sigma2"), py::arg("sigma_a2"), py::arg("pi_block"),
          py::arg("u_block"), py::arg("u_gate"), py::arg("z_normal"),
          "One block-Gibbs sweep for the bsBSLMM annotation-informed "
          "model. Mutates beta, gamma, zeta, r_rot in place. RNG draws "
          "(u_block, u_gate, z_normal) must be pre-generated by the "
          "Python orchestrator; see bsbslmm/bsbslmm_mcmc.py for the "
          "exact layout convention.");
}
