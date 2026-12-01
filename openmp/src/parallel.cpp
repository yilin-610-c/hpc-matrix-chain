#include "parallel.hpp"
#include "gemm.hpp"
#include "kernel_tiles.hpp"
#include "packed_kernel.hpp"

#include <algorithm>
#include <charconv>
#include <exception>
#include <limits>
#include <stdexcept>

#include <omp.h>

namespace chain {
namespace {

omp_sched_t runtime_kind(ScheduleKind kind) {
    switch (kind) {
        case ScheduleKind::static_schedule: return omp_sched_static;
        case ScheduleKind::dynamic: return omp_sched_dynamic;
        case ScheduleKind::guided: return omp_sched_guided;
    }
    throw std::runtime_error("invalid OpenMP schedule");
}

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

SplitMode parse_split_mode(const std::string& text) {
    if (text == "auto") return SplitMode::automatic;
    if (text == "off") return SplitMode::off;
    throw std::runtime_error("split must be auto or off");
}

const char* split_mode_name(SplitMode mode) {
    switch (mode) {
        case SplitMode::automatic: return "auto";
        case SplitMode::off: return "off";
    }
    throw std::runtime_error("invalid split mode");
}

Schedule parse_schedule(const std::string& text) {
    const auto comma = text.find(',');
    const auto kind = text.substr(0, comma);
    Schedule schedule{};
    if (kind == "static") schedule.kind = ScheduleKind::static_schedule;
    else if (kind == "dynamic") schedule.kind = ScheduleKind::dynamic;
    else if (kind == "guided") schedule.kind = ScheduleKind::guided;
    else throw std::runtime_error("schedule must be static, dynamic, or guided[,chunk]");
    if (comma != std::string::npos) {
        const char* begin = text.data() + comma + 1;
        const char* end = text.data() + text.size();
        const auto parsed = std::from_chars(begin, end, schedule.chunk);
        if (parsed.ec != std::errc{} || parsed.ptr != end || schedule.chunk <= 0) {
            throw std::runtime_error("schedule chunk must be a positive integer");
        }
    }
    return schedule;
}

std::string schedule_name(const Schedule& schedule) {
    std::string name;
    switch (schedule.kind) {
        case ScheduleKind::static_schedule: name = "static"; break;
        case ScheduleKind::dynamic: name = "dynamic"; break;
        case ScheduleKind::guided: name = "guided"; break;
        default: throw std::runtime_error("invalid OpenMP schedule");
    }
    if (schedule.chunk > 0) name += ',' + std::to_string(schedule.chunk);
    return name;
}

void validate_parallel_config(const ParallelConfig& config) {
    if (config.threads <= 0) throw std::runtime_error("threads must be positive");
    if (config.schedule.chunk < 0) throw std::runtime_error("schedule chunk must not be negative");
    (void)runtime_kind(config.schedule.kind);
    (void)split_mode_name(config.split);
}

void warm_up_openmp(int threads) {
    if (threads <= 0) throw std::runtime_error("threads must be positive");
    omp_set_dynamic(0);
    #pragma omp parallel num_threads(threads) default(none)
    {
        // Keep the otherwise empty region from being eliminated by the compiler.
        #pragma omp barrier
    }
}

std::size_t choose_split_parts(std::size_t tiles, std::size_t panels, int threads,
                               std::size_t M, std::size_t N) {
    constexpr long double target_efficiency = 0.85L;
    constexpr std::size_t parts_per_thread = 4;
    constexpr std::size_t scratch_elements = (256u * 1024u * 1024u) / sizeof(double);
    if (tiles == 0 || panels == 0 || threads <= 0 || M == 0 || N == 0)
        throw std::runtime_error("split planning needs positive dimensions and threads");
    if (threads == 1 || panels == 1) return 1;
    const auto team = static_cast<std::size_t>(threads);
    const auto limit = std::numeric_limits<std::size_t>::max();
    auto max_parts = std::min(panels, team > limit / parts_per_thread
                                      ? limit : team * parts_per_thread);
    // Unless output tiles are scarce, amortize each part over at least two panels.
    if (tiles >= team / 2 + team % 2) max_parts = std::min(max_parts, panels / 2);
    const auto ceil_div = [](std::size_t n, std::size_t d) { return 1 + (n - 1) / d; };
    const long double work_per_thread = static_cast<long double>(tiles) * panels / team;
    long double best_cost = static_cast<long double>(ceil_div(tiles, team)) * panels;
    if (work_per_thread / best_cost >= target_efficiency) return 1;
    std::size_t best = 1;
    for (std::size_t parts = 2; parts <= max_parts; ++parts) {
        if (parts > limit / tiles) break;
        const long double cost = static_cast<long double>(ceil_div(tiles * parts, team))
                               * ceil_div(panels, parts);
        if (cost < best_cost) { best = parts; best_cost = cost; }
        if (work_per_thread / cost >= target_efficiency) { best = parts; break; }
    }
    // Compare before multiplying: even one scratch plane can exceed size_t.
    if (M > scratch_elements / N) return 1;
    return std::min(best, 1 + scratch_elements / (M * N));
}

template <Kernel kernel>
int gemm_parallel_impl(const double* X, const double* Y, double* Z,
                       std::size_t M, std::size_t K, std::size_t N,
                       std::size_t ldx, std::size_t ldy, std::size_t ldz,
                       std::size_t block, const ParallelConfig& config,
                       std::size_t* actual_split = nullptr, std::size_t forced_parts = 0) {
    validate_parallel_config(config);
    if (block == 0) throw std::runtime_error("block size must be positive");
    if (!X || !Y || !Z) throw std::runtime_error("GEMM pointers must not be null");
    validate_layout(M, K, ldx);
    validate_layout(K, N, ldy);
    validate_layout(M, N, ldz);

    // Ceil division without M+block-1 overflow. Products of tile counts are
    // bounded by the validated number of output elements M*N.
    const std::size_t row_tiles = 1 + (M - 1) / block;
    const std::size_t col_tiles = 1 + (N - 1) / block;
    const auto tiles = row_tiles * col_tiles;
    const auto panels = 1 + (K - 1) / block;
    std::size_t parts = 1;
    if constexpr (kernel == Kernel::packed) {
        parts = forced_parts != 0 ? std::min(forced_parts, panels)
              : config.split == SplitMode::off ? 1
              : choose_split_parts(tiles, panels, config.threads, M, N);
    }
    std::vector<double, DefaultInitAllocator<double>> scratch;
    std::vector<std::size_t> boundaries;
    if (parts > 1) {
        constexpr std::size_t scratch_elements = (256u * 1024u * 1024u) / sizeof(double);
        if (parts > std::numeric_limits<std::size_t>::max() / tiles ||
            M > scratch_elements / N / (parts - 1))
            throw std::runtime_error("split scratch or work-unit count exceeds limit");
        scratch.resize((parts - 1) * M * N);
        boundaries.resize(parts + 1);
        std::size_t panel = 0, carry = 0;
        for (std::size_t part = 0; part < parts; ++part) {
            boundaries[part] = panel * block;
            panel += panels / parts;
            carry += panels % parts;
            if (carry >= parts) { ++panel; carry -= parts; }
        }
        boundaries[parts] = K;
    }
    double* partials = scratch.data();
    const int threads = config.threads;
    int actual_threads = 0;
    std::exception_ptr allocation_error;
    const auto kind = runtime_kind(config.schedule.kind);
    const int chunk = config.schedule.chunk != 0 ? config.schedule.chunk
                    : (kind == omp_sched_static ? 0 : 1);
    omp_set_dynamic(0);
    omp_set_schedule(kind, chunk);

    // Each output tile or (tile, part) has one owner for initialization.
    // Inputs and output storage are shared; local loop variables/acc are private.
    #pragma omp parallel num_threads(threads) default(none) \
        shared(X, Y, Z, actual_threads, allocation_error, partials, boundaries) \
        firstprivate(M, K, N, ldx, ldy, ldz, block, row_tiles, col_tiles, tiles, parts)
    {
        detail::PackedBuffers* buffers = nullptr;
        if constexpr (kernel == Kernel::packed) {
            try {
                buffers = &detail::thread_packed_buffers();
                buffers->allocate(M, K, N, block);
            } catch (...) {
                #pragma omp critical
                { allocation_error = std::current_exception(); }
            }
        }
        #pragma omp single
        actual_threads = omp_get_num_threads();

        if (!allocation_error) {
            if (parts > 1) {
                #pragma omp for collapse(2) schedule(runtime)
                for (std::size_t tile = 0; tile < tiles; ++tile) {
                    for (std::size_t part = 0; part < parts; ++part) {
                        const auto i0 = (tile % row_tiles) * block;
                        const auto j0 = (tile / row_tiles) * block;
                        double* output = part == 0 ? Z : partials + (part - 1) * M * N;
                        detail::compute_packed_tile(X, Y, output, ldx, ldy, part == 0 ? ldz : M,
                            i0, i0 + std::min(block, M - i0), j0, j0 + std::min(block, N - j0),
                            boundaries[part], boundaries[part + 1], block, *buffers, true);
                    }
                }
                // The preceding implicit barrier completes every partial plane.
                #pragma omp for schedule(runtime)
                for (std::size_t j = 0; j < N; ++j) {
                    for (std::size_t part = 1; part < parts; ++part) {
                        const double* input = partials + (part - 1) * M * N + j * M;
                        #pragma omp simd
                        for (std::size_t i = 0; i < M; ++i) Z[i + j * ldz] += input[i];
                    }
                }
            } else {
                #pragma omp for collapse(2) schedule(runtime)
                for (std::size_t tile_j = 0; tile_j < col_tiles; ++tile_j) {
                    for (std::size_t tile_i = 0; tile_i < row_tiles; ++tile_i) {
                        const auto j0 = tile_j * block;
                        const auto i0 = tile_i * block;
                        const auto j_end = j0 + std::min(block, N - j0);
                        const auto i_end = i0 + std::min(block, M - i0);
                        if constexpr (kernel == Kernel::packed) {
                            detail::compute_packed_tile(X, Y, Z, ldx, ldy, ldz,
                                                        i0, i_end, j0, j_end, K, block, *buffers);
                        } else {
                            // Clear only this worker's output tile, including remainders.
                            for (std::size_t j = j0; j < j_end; ++j) {
                                std::fill_n(Z + i0 + j * ldz, i_end - i0, 0.0);
                            }
                            for (std::size_t q0 = 0; q0 < K;) {
                                const auto q_end = q0 + std::min(block, K - q0);
                                if constexpr (kernel == Kernel::original) {
                                    detail::update_panel_original(X, Y, Z, ldx, ldy, ldz,
                                                                  i0, i_end, j0, j_end, q0, q_end);
                                } else {
                                    detail::update_panel_contiguous(X, Y, Z, ldx, ldy, ldz,
                                                                    i0, i_end, j0, j_end, q0, q_end);
                                }
                                q0 = q_end;
                            }
                        }
                    }
                }
            }
        }
    }  // Implicit synchronization: the entire output is complete on return.
    if (allocation_error) std::rethrow_exception(allocation_error);
    if (actual_split) *actual_split = parts;
    return actual_threads;
}

int gemm_parallel(const double* X, const double* Y, double* Z,
                  std::size_t M, std::size_t K, std::size_t N,
                  std::size_t ldx, std::size_t ldy, std::size_t ldz,
                  std::size_t block, const ParallelConfig& config) {
    return gemm_parallel_impl<Kernel::original>(X, Y, Z, M, K, N,
                                                 ldx, ldy, ldz, block, config);
}

int gemm_parallel_contiguous(const double* X, const double* Y, double* Z,
                             std::size_t M, std::size_t K, std::size_t N,
                             std::size_t ldx, std::size_t ldy, std::size_t ldz,
                             std::size_t block, const ParallelConfig& config) {
    return gemm_parallel_impl<Kernel::contiguous>(X, Y, Z, M, K, N,
                                                   ldx, ldy, ldz, block, config);
}

int gemm_parallel_packed(const double* X, const double* Y, double* Z,
                         std::size_t M, std::size_t K, std::size_t N,
                         std::size_t ldx, std::size_t ldy, std::size_t ldz,
                         std::size_t block, const ParallelConfig& config, std::size_t* actual_split) {
    return gemm_parallel_impl<Kernel::packed>(X, Y, Z, M, K, N,
                                             ldx, ldy, ldz, block, config, actual_split);
}

int detail::gemm_parallel_packed_parts(const double* X, const double* Y, double* Z,
                                      std::size_t M, std::size_t K, std::size_t N,
                                      std::size_t ldx, std::size_t ldy, std::size_t ldz,
                                      std::size_t block, const ParallelConfig& config,
                                      std::size_t parts, std::size_t* actual_split) {
    if (parts == 0) throw std::runtime_error("forced split parts must be positive");
    return gemm_parallel_impl<Kernel::packed>(X, Y, Z, M, K, N,
                                             ldx, ldy, ldz, block, config, actual_split, parts);
}

Matrix multiply_parallel(const Matrix& X, const Matrix& Y, std::size_t block,
                         const ParallelConfig& config, int* actual_threads) {
    validate_matrix(X);
    validate_matrix(Y);
    validate_parallel_config(config);
    if (block == 0) throw std::runtime_error("block size must be positive");
    if (X.cols != Y.rows) {
        throw std::runtime_error("incompatible multiply: X.cols must equal Y.rows");
    }
    Matrix Z(X.rows, Y.cols, Uninitialized{});
    const int team = gemm_parallel(X.data.data(), Y.data.data(), Z.data.data(),
                                  X.rows, X.cols, Y.cols, X.rows, Y.rows, Z.rows,
                                  block, config);
    if (actual_threads) *actual_threads = team;
    return Z;
}

Matrix multiply_parallel_contiguous(const Matrix& X, const Matrix& Y, std::size_t block,
                                    const ParallelConfig& config, int* actual_threads) {
    validate_matrix(X);
    validate_matrix(Y);
    validate_parallel_config(config);
    if (block == 0) throw std::runtime_error("block size must be positive");
    if (X.cols != Y.rows) throw std::runtime_error("incompatible multiply: X.cols must equal Y.rows");
    Matrix Z(X.rows, Y.cols, Uninitialized{});
    const int team = gemm_parallel_contiguous(X.data.data(), Y.data.data(), Z.data.data(),
                                               X.rows, X.cols, Y.cols, X.rows, Y.rows, Z.rows,
                                               block, config);
    if (actual_threads) *actual_threads = team;
    return Z;
}

Matrix multiply_parallel_packed(const Matrix& X, const Matrix& Y, std::size_t block,
                                const ParallelConfig& config, int* actual_threads,
                                std::size_t* actual_split) {
    validate_matrix(X);
    validate_matrix(Y);
    validate_parallel_config(config);
    if (block == 0) throw std::runtime_error("block size must be positive");
    if (X.cols != Y.rows) throw std::runtime_error("incompatible multiply: X.cols must equal Y.rows");
    Matrix Z(X.rows, Y.cols, Uninitialized{});
    const int team = gemm_parallel_packed(X.data.data(), Y.data.data(), Z.data.data(),
                                               X.rows, X.cols, Y.cols, X.rows, Y.rows, Z.rows,
                                               block, config, actual_split);
    if (actual_threads) *actual_threads = team;
    return Z;
}

}  // namespace chain
