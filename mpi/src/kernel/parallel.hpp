#ifndef PROJECT2_KERNEL_PARALLEL_HPP
#define PROJECT2_KERNEL_PARALLEL_HPP

#ifdef _OPENMP
#include <cstddef>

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

Schedule parse_schedule(const std::string& text);
std::string schedule_name(const Schedule& schedule);
void validate_parallel_config(const ParallelConfig& config);

// Same storage contract as gemm_naive. Returns the actual team size.
// For an empty product, returns 0 and sets actual_split to 0 if supplied.
int gemm_parallel_packed(const double* X, const double* Y, double* Z,
                         std::size_t M, std::size_t K, std::size_t N,
                         std::size_t ldx, std::size_t ldy, std::size_t ldz,
                         std::size_t block, const ParallelConfig& config,
                         std::size_t* actual_split = nullptr);

}  // namespace chain
#endif  // _OPENMP

#endif  // PROJECT2_KERNEL_PARALLEL_HPP
