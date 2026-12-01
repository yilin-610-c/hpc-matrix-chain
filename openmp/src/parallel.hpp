#pragma once

#include "matrix.hpp"

#include <string>

namespace chain {

enum class SplitMode { automatic, off };
SplitMode parse_split_mode(const std::string& text);
const char* split_mode_name(SplitMode mode);

enum class ScheduleKind { static_schedule, dynamic, guided };

struct Schedule {
    ScheduleKind kind;
    // 0 means no explicit chunk; positive values count scheduled work units.
    int chunk = 0;
};

struct ParallelConfig {
    int threads;
    Schedule schedule;
    SplitMode split = SplitMode::automatic;
};

struct ParallelStats {
    int first_threads = 0;
    int second_threads = 0;
};

Schedule parse_schedule(const std::string& text);
std::string schedule_name(const Schedule& schedule);
void validate_parallel_config(const ParallelConfig& config);
void warm_up_openmp(int threads);

// Number of K parts; 1 keeps the ordinary tile-parallel path.
std::size_t choose_split_parts(std::size_t tiles, std::size_t panels, int threads,
                               std::size_t M, std::size_t N);

// Same dimension, storage, and non-overlap contract as gemm_blocked.
// Returns the actual team size; num_threads explicitly overrides the env default.
int gemm_parallel(const double* X, const double* Y, double* Z,
                  std::size_t M, std::size_t K, std::size_t N,
                  std::size_t ldx, std::size_t ldy, std::size_t ldz,
                  std::size_t block, const ParallelConfig& config);
int gemm_parallel_contiguous(const double* X, const double* Y, double* Z,
                             std::size_t M, std::size_t K, std::size_t N,
                             std::size_t ldx, std::size_t ldy, std::size_t ldz,
                             std::size_t block, const ParallelConfig& config);

int gemm_parallel_packed(const double* X, const double* Y, double* Z,
                         std::size_t M, std::size_t K, std::size_t N,
                         std::size_t ldx, std::size_t ldy, std::size_t ldz,
                         std::size_t block, const ParallelConfig& config,
                         std::size_t* actual_split = nullptr);

namespace detail {
// Internal entry point for forced-part contract tests.
int gemm_parallel_packed_parts(const double* X, const double* Y, double* Z,
                               std::size_t M, std::size_t K, std::size_t N,
                               std::size_t ldx, std::size_t ldy, std::size_t ldz,
                               std::size_t block, const ParallelConfig& config,
                               std::size_t parts, std::size_t* actual_split = nullptr);
}

Matrix multiply_parallel(const Matrix& X, const Matrix& Y, std::size_t block,
                         const ParallelConfig& config, int* actual_threads = nullptr);
Matrix multiply_parallel_contiguous(const Matrix& X, const Matrix& Y, std::size_t block,
                                    const ParallelConfig& config, int* actual_threads = nullptr);
Matrix multiply_parallel_packed(const Matrix& X, const Matrix& Y, std::size_t block,
                                const ParallelConfig& config, int* actual_threads = nullptr,
                                std::size_t* actual_split = nullptr);

}  // namespace chain
