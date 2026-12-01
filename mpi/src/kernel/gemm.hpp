#ifndef PROJECT2_KERNEL_GEMM_HPP
#define PROJECT2_KERNEL_GEMM_HPP

#include "matrix_io.hpp"
#ifdef _OPENMP
#include "parallel.hpp"
#endif

namespace chain {

// Z = X * Y, where X is M x K, Y is K x N, and Z is M x N.
// Column-major; ld is the element stride between starts of adjacent columns.
// Each pointer must cover its stated dimensions/strides. Z must not overlap X/Y.
// Any zero dimension is a no-op, including K == 0. Otherwise Z is overwritten.
void gemm_naive(const double* X, const double* Y, double* Z,
                std::size_t M, std::size_t K, std::size_t N,
                std::size_t ldx, std::size_t ldy, std::size_t ldz);

// Same storage contract as gemm_naive. Nonempty products require block >= 1.
void gemm_blocked_packed(const double* X, const double* Y, double* Z,
                         std::size_t M, std::size_t K, std::size_t N,
                         std::size_t ldx, std::size_t ldy, std::size_t ldz,
                         std::size_t block);

// Matrix fields are public, so validate before accessing their storage.
void validate_matrix(const Matrix& matrix);

}  // namespace chain

#endif  // PROJECT2_KERNEL_GEMM_HPP
