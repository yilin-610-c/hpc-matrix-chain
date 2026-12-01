#include "gemm.hpp"
#include "packed_kernel.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace chain {
namespace {

void validate_layout(std::size_t rows, std::size_t cols, std::size_t ld) {
    if (rows == 0 || cols == 0 || ld < rows) {
        throw std::runtime_error("GEMM needs positive dimensions and ld >= rows");
    }
    const auto max_elements = std::numeric_limits<std::size_t>::max() / sizeof(double);
    if (rows > max_elements || (cols - 1) > (max_elements - rows) / ld) {
        throw std::runtime_error("GEMM layout exceeds addressable storage");
    }
}

}  // namespace

void validate_matrix(const Matrix& matrix) {
    if (matrix.rows == 0 || matrix.cols == 0 ||
        matrix.rows > std::numeric_limits<std::size_t>::max() / matrix.cols ||
        matrix.rows * matrix.cols != matrix.data.size()) {
        throw std::runtime_error("matrix dimensions do not match its storage");
    }
}

static void gemm_naive_nonempty(const double* X, const double* Y, double* Z,
                std::size_t M, std::size_t K, std::size_t N,
                std::size_t ldx, std::size_t ldy, std::size_t ldz) {
    if (X == nullptr || Y == nullptr || Z == nullptr) {
        throw std::runtime_error("GEMM pointers must not be null");
    }
    validate_layout(M, K, ldx);
    validate_layout(K, N, ldy);
    validate_layout(M, N, ldz);

    // One dot product per output element: deliberately unblocked and serial.
    for (std::size_t j = 0; j < N; ++j) {
        for (std::size_t i = 0; i < M; ++i) {
            double acc = 0.0;
            for (std::size_t q = 0; q < K; ++q) {
                acc += X[i + q * ldx] * Y[q + j * ldy];
            }
            Z[i + j * ldz] = acc;
        }
    }
}

static void gemm_blocked_packed_nonempty(const double* X, const double* Y, double* Z,
                         std::size_t M, std::size_t K, std::size_t N,
                         std::size_t ldx, std::size_t ldy, std::size_t ldz,
                         std::size_t block) {
    if (block == 0) throw std::runtime_error("block size must be positive");
    if (!X || !Y || !Z) throw std::runtime_error("GEMM pointers must not be null");
    validate_layout(M, K, ldx);
    validate_layout(K, N, ldy);
    validate_layout(M, N, ldz);
    auto& buffers = detail::thread_packed_buffers();
    buffers.allocate(M, K, N, block);
    for (std::size_t j0 = 0; j0 < N;) {
        const auto j_end = j0 + std::min(block, N - j0);
        for (std::size_t i0 = 0; i0 < M;) {
            const auto i_end = i0 + std::min(block, M - i0);
            detail::compute_packed_tile(X, Y, Z, ldx, ldy, ldz,
                                        i0, i_end, j0, j_end, K, block, buffers);
            i0 = i_end;
        }
        j0 = j_end;
    }
}

void gemm_naive(const double* X, const double* Y, double* Z,
                std::size_t M, std::size_t K, std::size_t N,
                std::size_t ldx, std::size_t ldy, std::size_t ldz) {
    if (M == 0 || K == 0 || N == 0) return;
    gemm_naive_nonempty(X, Y, Z, M, K, N, ldx, ldy, ldz);
}

void gemm_blocked_packed(const double* X, const double* Y, double* Z,
                         std::size_t M, std::size_t K, std::size_t N,
                         std::size_t ldx, std::size_t ldy, std::size_t ldz,
                         std::size_t block) {
    if (M == 0 || K == 0 || N == 0) return;
    gemm_blocked_packed_nonempty(X, Y, Z, M, K, N, ldx, ldy, ldz, block);
}

}  // namespace chain
