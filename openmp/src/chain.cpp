#include "chain.hpp"
#include "gemm.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace chain {
namespace {

// A sum of two products 2*a*b*c needs at most 194 bits for 64-bit dimensions.
// 7 base-2^32 digits provide 224 bits. This small integer helper keeps auto
// exact even when nearly equal counts exceed uint64_t or floating precision.
using Count = std::array<std::uint32_t, 7>;
static_assert(std::numeric_limits<std::size_t>::digits <= 64);

Count add_counts(const Count& a, const Count& b) {
    Count result{};
    std::uint64_t carry = 0;
    for (std::size_t i = 0; i < result.size(); ++i) {
        const std::uint64_t sum = static_cast<std::uint64_t>(a[i]) + b[i] + carry;
        result[i] = static_cast<std::uint32_t>(sum);
        carry = sum >> 32;
    }
    return result;
}

Count multiply_count(Count value, std::size_t factor) {
    Count result{};
    // Binary multiplication by repeated doubling; only used for planning.
    while (factor != 0) {
        if ((factor & 1) != 0) {// if factor is odd
            result = add_counts(result, value);
        }
        factor >>= 1;
        if (factor != 0) {
            value = add_counts(value, value);
        }
    }
    return result;
}

Count gemm_flops(std::size_t a, std::size_t b, std::size_t c) {
    Count result{};
    result[0] = 2;
    return multiply_count(multiply_count(multiply_count(result, a), b), c);
}

long double approximate_count(const Count& value) {
    long double result = 0;
    for (auto it = value.rbegin(); it != value.rend(); ++it) {
        result = result * 4294967296.0L + *it;
    }
    return result;
}

}  // namespace

Association parse_association(const std::string& text) {
    if (text == "left") return Association::left;
    if (text == "right") return Association::right;
    if (text == "auto") return Association::automatic;
    throw std::runtime_error("association must be left, right, or auto");
}

const char* association_name(Association association) {
    switch (association) {
        case Association::left: return "left";
        case Association::right: return "right";
        case Association::automatic: return "auto";
    }
    throw std::runtime_error("invalid association");
}

Implementation parse_implementation(const std::string& text) {
    if (text == "naive") return Implementation::naive;
    if (text == "serial") return Implementation::serial;
    if (text == "omp") return Implementation::omp;
    throw std::runtime_error("implementation must be naive, serial, or omp");
}

const char* implementation_name(Implementation implementation) {
    switch (implementation) {
        case Implementation::naive: return "naive";
        case Implementation::serial: return "serial";
        case Implementation::omp: return "omp";
    }
    throw std::runtime_error("invalid implementation");
}

ChainPlan plan_chain(std::size_t m, std::size_t k, std::size_t n, std::size_t p,
                     Association requested) {
    if (m == 0 || k == 0 || n == 0 || p == 0) {
        throw std::runtime_error("chain dimensions must be positive");
    }
    const Count left = add_counts(gemm_flops(m, k, n), gemm_flops(m, n, p));
    const Count right = add_counts(gemm_flops(k, n, p), gemm_flops(m, k, p));
    Association selected = requested;
    if (requested == Association::automatic) {
        // Compare most significant digits first; equality must select right.
        const bool left_is_smaller = std::lexicographical_compare(
            left.rbegin(), left.rend(), right.rbegin(), right.rend());
        selected = left_is_smaller ? Association::left : Association::right;
    } else if (requested != Association::left && requested != Association::right) {
        throw std::runtime_error("invalid association");
    }
    return {selected, approximate_count(left), approximate_count(right)};
}

Matrix run_chain(const Matrix& A, const Matrix& B, const Matrix& C,
                 const RunConfig& config, RunStats* stats) {
    validate_matrix(A);
    validate_matrix(B);
    validate_matrix(C);
    if (A.cols != B.rows || B.cols != C.rows) {
        throw std::runtime_error("incompatible chain: A.cols != B.rows or B.cols != C.rows");
    }
    (void)kernel_name(config.kernel);
    (void)implementation_name(config.implementation);
    if (config.implementation == Implementation::naive) {
        if (config.kernel == Kernel::packed) throw std::runtime_error("naive does not support packed kernel");
        if (config.block != 0) throw std::runtime_error("naive implementation does not use block size");
    } else if (config.block == 0) {
        throw std::runtime_error("blocked implementation needs positive block size");
    }
    if (config.implementation == Implementation::omp) {
        validate_parallel_config(config.parallel);
    } else if (config.parallel.threads != 1 ||
               config.parallel.schedule.kind != ScheduleKind::static_schedule ||
               config.parallel.schedule.chunk != 0) {
        throw std::runtime_error("serial and naive implementations require one thread and no schedule");
    }

    const auto plan = plan_chain(A.rows, A.cols, B.cols, C.cols, config.association);
    RunStats observed{plan.selected, 1, 1};
    const auto multiply = [&](const Matrix& X, const Matrix& Y, int& team, std::size_t& split) -> Matrix {
        switch (config.implementation) {
            case Implementation::naive:
                return config.kernel == Kernel::original
                    ? multiply_naive(X, Y) : multiply_unblocked_contiguous(X, Y);
            case Implementation::serial:
                if (config.kernel == Kernel::packed) return multiply_blocked_packed(X, Y, config.block);
                return config.kernel == Kernel::original
                    ? multiply_blocked(X, Y, config.block)
                    : multiply_blocked_contiguous(X, Y, config.block);
            case Implementation::omp:
                if (config.kernel == Kernel::packed)
                    return multiply_parallel_packed(X, Y, config.block, config.parallel, &team, &split);
                return config.kernel == Kernel::original
                    ? multiply_parallel(X, Y, config.block, config.parallel, &team)
                    : multiply_parallel_contiguous(X, Y, config.block, config.parallel, &team);
        }
        throw std::runtime_error("invalid implementation");
    };
    const auto timed_multiply = [&](const Matrix& X, const Matrix& Y,
                                    int& team, double& seconds, std::size_t& split) {
        const auto start = std::chrono::steady_clock::now();
        Matrix Z = multiply(X, Y, team, split);
        seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        return Z;
    };
    if (plan.selected == Association::left) {
        const Matrix T = timed_multiply(A, B, observed.first_threads, observed.first_seconds, observed.first_split);
        Matrix D = timed_multiply(T, C, observed.second_threads, observed.second_seconds, observed.second_split);
        if (stats) *stats = observed;
        return D;
    }
    const Matrix T = timed_multiply(B, C, observed.first_threads, observed.first_seconds, observed.first_split);
    Matrix D = timed_multiply(A, T, observed.second_threads, observed.second_seconds, observed.second_split);
    if (stats) *stats = observed;
    return D;
}

Matrix chain_naive(const Matrix& A, const Matrix& B, const Matrix& C,
                   Association requested) {
    return run_chain(A, B, C, {Implementation::naive, Kernel::original, requested});
}

Matrix chain_blocked(const Matrix& A, const Matrix& B, const Matrix& C,
                     Association requested, std::size_t block) {
    return run_chain(A, B, C, {Implementation::serial, Kernel::original, requested, block});
}

Matrix chain_parallel(const Matrix& A, const Matrix& B, const Matrix& C,
                      Association requested, std::size_t block,
                      const ParallelConfig& config, ParallelStats* stats) {
    RunStats observed{};
    Matrix D = run_chain(A, B, C,
                         {Implementation::omp, Kernel::original, requested, block, config},
                         &observed);
    if (stats) *stats = {observed.first_threads, observed.second_threads};
    return D;
}

}  // namespace chain
