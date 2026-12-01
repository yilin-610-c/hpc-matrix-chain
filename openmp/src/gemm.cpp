#include "gemm.hpp"
#include "kernel_tiles.hpp"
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

Kernel parse_kernel(const std::string& text) {
    if (text == "original") return Kernel::original;
    if (text == "contiguous") return Kernel::contiguous;
    if (text == "packed") return Kernel::packed;
    throw std::runtime_error("kernel must be original, contiguous, or packed");
}

const char* kernel_name(Kernel kernel) {
    switch (kernel) {
        case Kernel::original: return "original";
        case Kernel::contiguous: return "contiguous";
        case Kernel::packed: return "packed";
    }
    throw std::runtime_error("invalid kernel");
}

void validate_matrix(const Matrix& matrix) {
    if (matrix.rows == 0 || matrix.cols == 0 ||
        matrix.rows > std::numeric_limits<std::size_t>::max() / matrix.cols ||
        matrix.rows * matrix.cols != matrix.data.size()) {
        throw std::runtime_error("matrix dimensions do not match its storage");
    }
}

void gemm_naive(const double* X, const double* Y, double* Z,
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

Matrix multiply_naive(const Matrix& X, const Matrix& Y) {
    validate_matrix(X);
    validate_matrix(Y);
    if (X.cols != Y.rows) {
        throw std::runtime_error("incompatible multiply: X.cols must equal Y.rows");
    }
    Matrix Z(X.rows, Y.cols, Uninitialized{});
    gemm_naive(X.data.data(), Y.data.data(), Z.data.data(),
               X.rows, X.cols, Y.cols, X.rows, Y.rows, Z.rows);
    return Z;
}

void gemm_unblocked_contiguous(const double* X, const double* Y, double* Z,
                               std::size_t M, std::size_t K, std::size_t N,
                               std::size_t ldx, std::size_t ldy, std::size_t ldz) {
    if (!X || !Y || !Z) throw std::runtime_error("GEMM pointers must not be null");
    validate_layout(M, K, ldx);
    validate_layout(K, N, ldy);
    validate_layout(M, N, ldz);
    for (std::size_t j = 0; j < N; ++j) std::fill_n(Z + j * ldz, M, 0.0);
    detail::update_panel_contiguous(X, Y, Z, ldx, ldy, ldz, 0, M, 0, N, 0, K);
}

Matrix multiply_unblocked_contiguous(const Matrix& X, const Matrix& Y) {
    validate_matrix(X);
    validate_matrix(Y);
    if (X.cols != Y.rows) throw std::runtime_error("incompatible multiply: X.cols must equal Y.rows");
    Matrix Z(X.rows, Y.cols, Uninitialized{});
    gemm_unblocked_contiguous(X.data.data(), Y.data.data(), Z.data.data(),
                              X.rows, X.cols, Y.cols, X.rows, Y.rows, Z.rows);
    return Z;
}

void gemm_blocked(const double* X, const double* Y, double* Z,
                  std::size_t M, std::size_t K, std::size_t N,
                  std::size_t ldx, std::size_t ldy, std::size_t ldz,
                  std::size_t block) {
    if (block == 0) {
        throw std::runtime_error("block size must be positive");
    }
    if (X == nullptr || Y == nullptr || Z == nullptr) {
        throw std::runtime_error("GEMM pointers must not be null");
    }
    validate_layout(M, K, ldx);
    validate_layout(K, N, ldy);
    validate_layout(M, N, ldz);

    // Clear only the logical output; preserve padding in a parent matrix.
    for (std::size_t j = 0; j < N; ++j) {
        std::fill_n(Z + j * ldz, M, 0.0);
    }
    for (std::size_t j0 = 0; j0 < N;) {
        const auto j_end = j0 + std::min(block, N - j0);
        for (std::size_t i0 = 0; i0 < M;) {
            const auto i_end = i0 + std::min(block, M - i0);
            for (std::size_t q0 = 0; q0 < K;) {
                const auto q_end = q0 + std::min(block, K - q0);
                detail::update_panel_original(X, Y, Z, ldx, ldy, ldz,
                                              i0, i_end, j0, j_end, q0, q_end);
                // Advancing to the clipped end also avoids start+block overflow.
                q0 = q_end;
            }
            i0 = i_end;
        }
        j0 = j_end;
    }
}

Matrix multiply_blocked(const Matrix& X, const Matrix& Y, std::size_t block) {
    validate_matrix(X);
    validate_matrix(Y);
    if (block == 0) {
        throw std::runtime_error("block size must be positive");
    }
    if (X.cols != Y.rows) {
        throw std::runtime_error("incompatible multiply: X.cols must equal Y.rows");
    }
    Matrix Z(X.rows, Y.cols, Uninitialized{});
    gemm_blocked(X.data.data(), Y.data.data(), Z.data.data(),
                 X.rows, X.cols, Y.cols, X.rows, Y.rows, Z.rows, block);
    return Z;
}

void gemm_blocked_contiguous(const double* X, const double* Y, double* Z,
                             std::size_t M, std::size_t K, std::size_t N,
                             std::size_t ldx, std::size_t ldy, std::size_t ldz,
                             std::size_t block) {
    if (block == 0) throw std::runtime_error("block size must be positive");
    if (!X || !Y || !Z) throw std::runtime_error("GEMM pointers must not be null");
    validate_layout(M, K, ldx);
    validate_layout(K, N, ldy);
    validate_layout(M, N, ldz);
    for (std::size_t j = 0; j < N; ++j) std::fill_n(Z + j * ldz, M, 0.0);
    for (std::size_t j0 = 0; j0 < N;) {
        const auto j_end = j0 + std::min(block, N - j0);
        for (std::size_t i0 = 0; i0 < M;) {
            const auto i_end = i0 + std::min(block, M - i0);
            for (std::size_t q0 = 0; q0 < K;) {
                const auto q_end = q0 + std::min(block, K - q0);
                detail::update_panel_contiguous(X, Y, Z, ldx, ldy, ldz,
                                                i0, i_end, j0, j_end, q0, q_end);
                q0 = q_end;
            }
            i0 = i_end;
        }
        j0 = j_end;
    }
}

Matrix multiply_blocked_contiguous(const Matrix& X, const Matrix& Y, std::size_t block) {
    validate_matrix(X);
    validate_matrix(Y);
    if (X.cols != Y.rows) throw std::runtime_error("incompatible multiply: X.cols must equal Y.rows");
    Matrix Z(X.rows, Y.cols, Uninitialized{});
    gemm_blocked_contiguous(X.data.data(), Y.data.data(), Z.data.data(),
                            X.rows, X.cols, Y.cols, X.rows, Y.rows, Z.rows, block);
    return Z;
}

void gemm_blocked_packed(const double* X, const double* Y, double* Z,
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

Matrix multiply_blocked_packed(const Matrix& X, const Matrix& Y, std::size_t block) {
    validate_matrix(X);
    validate_matrix(Y);
    if (X.cols != Y.rows) throw std::runtime_error("incompatible multiply: X.cols must equal Y.rows");
    Matrix Z(X.rows, Y.cols, Uninitialized{});
    gemm_blocked_packed(X.data.data(), Y.data.data(), Z.data.data(),
                            X.rows, X.cols, Y.cols, X.rows, Y.rows, Z.rows, block);
    return Z;
}

}  // namespace chain
