#pragma once

#include "matrix.hpp"

namespace chain {

enum class Kernel { original, contiguous, packed };
Kernel parse_kernel(const std::string& text);
const char* kernel_name(Kernel kernel);

// Z = X * Y, where X is M x K, Y is K x N, and Z is M x N.
// Column-major; ld is the element stride between starts of adjacent columns.
// Each pointer must cover its stated dimensions/strides. Z must not overlap X/Y.
// All dimensions are positive. Existing values of Z are overwritten.
void gemm_naive(const double* X, const double* Y, double* Z,
                std::size_t M, std::size_t K, std::size_t N,
                std::size_t ldx, std::size_t ldy, std::size_t ldz);

Matrix multiply_naive(const Matrix& X, const Matrix& Y);

// Unblocked j/q/i variant for the optional blocking x loop-order study.
void gemm_unblocked_contiguous(const double* X, const double* Y, double* Z,
                               std::size_t M, std::size_t K, std::size_t N,
                               std::size_t ldx, std::size_t ldy, std::size_t ldz);
Matrix multiply_unblocked_contiguous(const Matrix& X, const Matrix& Y);

// Same storage/aliasing contract as gemm_naive. block >= 1.
// Serial baseline: B x B output tiles, accumulated over B-wide K panels.
void gemm_blocked(const double* X, const double* Y, double* Z,
                  std::size_t M, std::size_t K, std::size_t N,
                  std::size_t ldx, std::size_t ldy, std::size_t ldz,
                  std::size_t block);
Matrix multiply_blocked(const Matrix& X, const Matrix& Y, std::size_t block);

void gemm_blocked_contiguous(const double* X, const double* Y, double* Z,
                             std::size_t M, std::size_t K, std::size_t N,
                             std::size_t ldx, std::size_t ldy, std::size_t ldz,
                             std::size_t block);
Matrix multiply_blocked_contiguous(const Matrix& X, const Matrix& Y, std::size_t block);

void gemm_blocked_packed(const double* X, const double* Y, double* Z,
                         std::size_t M, std::size_t K, std::size_t N,
                         std::size_t ldx, std::size_t ldy, std::size_t ldz,
                         std::size_t block);
Matrix multiply_blocked_packed(const Matrix& X, const Matrix& Y, std::size_t block);

// Matrix fields are public, so validate before accessing their storage.
void validate_matrix(const Matrix& matrix);

}  // namespace chain
