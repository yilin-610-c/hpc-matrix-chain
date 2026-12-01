#include "chain.hpp"
#include "gemm.hpp"
#include "parallel.hpp"
#include "verify.hpp"

#include <algorithm>
#include <exception>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

#include <omp.h>

namespace {
int checks = 0;
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
    ++checks;
}
template<class Function>
void rejects(Function function) {
    try { function(); } catch (const std::runtime_error&) { ++checks; return; }
    throw std::runtime_error("invalid input accepted");
}
}  // namespace

int main() {
    try {
        std::mt19937 generator(3032);
        std::uniform_real_distribution<double> random(-1, 1);
        for (const auto& dims : {std::vector<std::size_t>{1, 1, 1, 1}, {7, 5, 9, 3},
                                {1, 13, 2, 7}, {13, 2, 7, 1}}) {
            chain::Matrix A(dims[0], dims[1]), B(dims[1], dims[2]), C(dims[2], dims[3]);
            for (auto* matrix : {&A, &B, &C})
                for (double& value : matrix->data) value = random(generator);
            for (auto assoc : {chain::Association::left, chain::Association::right,
                               chain::Association::automatic}) {
                const auto selected = chain::plan_chain(A.rows, A.cols, B.cols, C.cols, assoc).selected;
                const auto reference = chain::chain_naive(A, B, C, selected);
                for (const char* name : {"static", "static,2", "dynamic", "dynamic,2", "guided", "guided,2"}) {
                    for (int threads : {1, 2, 4}) {
                        for (std::size_t block : {std::size_t{1}, std::size_t{3}, std::size_t{64},
                                                  std::numeric_limits<std::size_t>::max()}) {
                            const chain::ParallelConfig config{threads, chain::parse_schedule(name)};
                            chain::ParallelStats stats;
                            const auto actual = chain::chain_parallel(A, B, C, assoc, block, config, &stats);
                            require(chain::verify_result(actual, reference).passed, "parallel residual failed");
                            require(stats.first_threads == threads && stats.second_threads == threads,
                                    "requested team size not used");
                            omp_sched_t kind;
                            int chunk;
                            omp_get_schedule(&kind, &chunk);
                            const auto expected = config.schedule.kind == chain::ScheduleKind::static_schedule
                                ? omp_sched_static : (config.schedule.kind == chain::ScheduleKind::dynamic
                                ? omp_sched_dynamic : omp_sched_guided);
                            require(kind == expected, "runtime schedule kind did not change");
                            if (config.schedule.chunk > 0 || expected != omp_sched_static) {
                                require(chunk == (config.schedule.chunk ? config.schedule.chunk : 1),
                                        "runtime chunk did not change");
                            }
                        }
                    }
                }
            }
        }

        // Repeated parallel writes with offsets/padding, and NaN initial output.
        std::vector<double> x(22, -777), y(24, -777), z(22, -777);
        for (std::size_t q = 0; q < 5; ++q)
            for (std::size_t i = 0; i < 3; ++i) x[1 + i + q * 4] = 1;
        for (std::size_t j = 0; j < 3; ++j)
            for (std::size_t q = 0; q < 5; ++q) y[1 + q + j * 7] = 2;
        const auto x_before = x, y_before = y;
        auto expected = z;
        for (std::size_t j = 0; j < 3; ++j)
            for (std::size_t i = 0; i < 3; ++i) expected[1 + i + j * 6] = 10;
        for (const char* name : {"static,1", "dynamic,1", "guided,1"}) {
            const chain::ParallelConfig config{4, chain::parse_schedule(name)};
            for (int repeat = 0; repeat < 20; ++repeat) {
                std::fill(z.begin(), z.end(), -777);
                for (std::size_t j = 0; j < 3; ++j)
                    for (std::size_t i = 0; i < 3; ++i)
                        z[1 + i + j * 6] = std::numeric_limits<double>::quiet_NaN();
                chain::gemm_parallel(x.data() + 1, y.data() + 1, z.data() + 1,
                                    3, 5, 3, 4, 7, 6, 2, config);
                require(z == expected && x == x_before && y == y_before,
                        "parallel panel overwrite or input preservation failed");
            }
        }
        for (const char* text : {"", "auto", "static,", "dynamic,0", "guided,-1", "static,2,3",
                                 "guided,abc", "static,999999999999999999999"}) {
            rejects([&] { chain::parse_schedule(text); });
        }
        chain::ParallelConfig config{2, chain::parse_schedule("static")};
        rejects([&] { chain::gemm_parallel(x.data(), y.data(), z.data(), 3, 5, 3, 4, 7, 6, 0, config); });
        rejects([&] { chain::gemm_parallel(nullptr, y.data(), z.data(), 3, 5, 3, 4, 7, 6, 2, config); });
        rejects([&] { chain::gemm_parallel(x.data(), y.data(), z.data(), 3, 5, 3, 2, 7, 6, 2, config); });
        rejects([&] { chain::gemm_parallel(x.data(), y.data(), z.data(), 0, 5, 3, 4, 7, 6, 2, config); });
        chain::Matrix A(2, 3), B(3, 2), C(2, 1);
        require(chain::verify_result(chain::chain_parallel(A, B, C, chain::Association::left, 2, config),
                                     chain::Matrix(2, 1)).passed, "zero parallel chain failed");
        rejects([&] { chain::chain_parallel(A, A, C, chain::Association::left, 2, config); });
        config.threads = 0;
        rejects([&] { chain::multiply_parallel(A, B, 2, config); });
        config.threads = 2; config.schedule.chunk = -1;
        rejects([&] { chain::multiply_parallel(A, B, 2, config); });
        std::cout << "PASS: " << checks << " OpenMP checks\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
