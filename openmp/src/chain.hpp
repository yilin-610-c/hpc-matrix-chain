#pragma once

#include "matrix.hpp"
#include "gemm.hpp"
#include "parallel.hpp"

namespace chain {

enum class Association { left, right, automatic };
enum class Implementation { naive, serial, omp };

Association parse_association(const std::string& text);
const char* association_name(Association association);
Implementation parse_implementation(const std::string& text);
const char* implementation_name(Implementation implementation);

struct ChainPlan {
    Association selected;
    // For human-readable reporting; selection uses exact integer counts.
    long double left_flops;
    long double right_flops;
};

ChainPlan plan_chain(std::size_t m, std::size_t k, std::size_t n, std::size_t p,
                     Association requested);

struct RunConfig {
    Implementation implementation;
    Kernel kernel;
    Association association;
    std::size_t block = 0;
    ParallelConfig parallel{1, {ScheduleKind::static_schedule, 0}};
};

struct RunStats {
    Association selected;
    int first_threads;
    int second_threads;
    double first_seconds = 0;
    double second_seconds = 0;
    std::size_t first_split = 1;
    std::size_t second_split = 1;
};

// Single two-GEMM computation entry point for the public CLI and benchmark.
// The implementation/kernel choice is made before each GEMM's compute loops.
Matrix run_chain(const Matrix& A, const Matrix& B, const Matrix& C,
                 const RunConfig& config, RunStats* stats = nullptr);
Matrix chain_naive(const Matrix& A, const Matrix& B, const Matrix& C,
                   Association requested);

Matrix chain_blocked(const Matrix& A, const Matrix& B, const Matrix& C,
                     Association requested, std::size_t block);

Matrix chain_parallel(const Matrix& A, const Matrix& B, const Matrix& C,
                      Association requested, std::size_t block,
                      const ParallelConfig& config, ParallelStats* stats = nullptr);

}  // namespace chain
