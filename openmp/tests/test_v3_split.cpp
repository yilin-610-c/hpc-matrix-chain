#include "parallel.hpp"
#include "packed_kernel.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {
int checks = 0;
constexpr double sentinel = -12345.0;

void check_case(std::size_t M, std::size_t K, std::size_t N, std::size_t block, bool integer) {
    const auto ldx = M + 3, ldy = K + 5, ldz = M + 7;
    const auto panels = 1 + (K - 1) / block;
    std::vector<double> x(2 + ldx * K, sentinel), y(2 + ldy * N, sentinel);
    std::vector<double> z(2 + ldz * N, sentinel);
    double* X = x.data() + 1;
    double* Y = y.data() + 1;
    double* Z = z.data() + 1;
    std::mt19937 generator(3032);
    std::uniform_real_distribution<double> random(-1.0, 1.0);
    const auto value = [&]() {
        return integer ? static_cast<double>(static_cast<int>(generator() % 7) - 3) : random(generator);
    };
    for (std::size_t q = 0; q < K; ++q)
        for (std::size_t i = 0; i < M; ++i) X[i + q * ldx] = value();
    for (std::size_t j = 0; j < N; ++j)
        for (std::size_t q = 0; q < K; ++q) Y[q + j * ldy] = value();
    const auto old_x = x, old_y = y;
    std::vector<long double> expected(M * N);
    for (std::size_t j = 0; j < N; ++j)
        for (std::size_t i = 0; i < M; ++i)
            for (std::size_t q = 0; q < K; ++q)
                expected[i + j * M] += static_cast<long double>(X[i + q * ldx]) * Y[q + j * ldy];
    for (std::size_t forced : {std::size_t{2}, std::size_t{3}, panels, panels + 3}) {
        std::vector<double> first;
        for (const char* schedule : {"static", "static,3", "dynamic,1", "guided,2"}) {
            for (int repeat = 0; repeat < 2; ++repeat) {
                std::fill(z.begin(), z.end(), sentinel);
                for (std::size_t j = 0; j < N; ++j)
                    std::fill_n(Z + j * ldz, M, std::numeric_limits<double>::quiet_NaN());
                const chain::ParallelConfig config{3, chain::parse_schedule(schedule)};
                std::size_t actual_parts = 0;
                if (chain::detail::gemm_parallel_packed_parts(X, Y, Z, M, K, N, ldx, ldy, ldz,
                        block, config, forced, &actual_parts) != 3 || actual_parts != std::min(forced, panels))
                    throw std::runtime_error("forced split ignored parts or team");
                long double error = 0, norm = 0;
                for (std::size_t index = 0; index < z.size(); ++index) {
                    const bool logical = index >= 1 && index < 1 + ldz * N && (index - 1) % ldz < M;
                    if (!logical) {
                        if (z[index] != sentinel) throw std::runtime_error("split modified padding");
                    } else {
                        const auto ref = expected[(index - 1) % ldz + (index - 1) / ldz * M];
                        if (!std::isfinite(z[index])) throw std::runtime_error("split left NaN output");
                        if (integer && z[index] != ref) throw std::runtime_error("inexact split integer output");
                        const long double diff = z[index] - ref;
                        error += diff * diff;
                        norm += ref * ref;
                    }
                }
                if (std::sqrt(error / (norm == 0 ? 1 : norm)) >= 1e-12L)
                    throw std::runtime_error("split differs from long-double oracle");
                if (x != old_x || y != old_y) throw std::runtime_error("split modified inputs");
                if (first.empty()) first = z;
                if (std::memcmp(first.data(), z.data(), z.size() * sizeof(double)) != 0)
                    throw std::runtime_error("split differs across schedules/repetitions");
                ++checks;
            }
        }
    }
}
}  // namespace

int main() {
    try {
        const auto mr = chain::detail::packed_mr, nr = chain::detail::packed_nr;
        for (std::size_t block : {1, 3, 7, 16, 128})
            for (std::size_t K : {block + 1, 2 * block + 3, 5 * block - 1})
                for (bool integer : {false, true}) {
                    check_case(mr + 1, K, nr + 1, block, integer);
                    check_case(1, K, 1, block, integer);
                    check_case(2 * mr - 1, K, 2 * nr + 3, block, integer);
                }
        check_case(3, 5, 7, std::numeric_limits<std::size_t>::max(), false);
        double x = 1, y = 2, z = sentinel;
        bool rejected = false;
        try { chain::detail::gemm_parallel_packed_parts(&x, &y, &z, 1, 1, 1, 1, 1, 1,
                    1, {1, {chain::ScheduleKind::static_schedule, 0}}, 0); }
        catch (const std::runtime_error&) { rejected = true; }
        if (!rejected || z != sentinel) throw std::runtime_error("zero forced split accepted or wrote output");
        std::cout << "PASS: " << checks + 1 << " forced-split stride/oracle/schedule/repeat checks\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
