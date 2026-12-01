#ifdef TEST_MAIN
#include "gemm.hpp"

#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
void check_product(std::size_t k, std::size_t block) {
    constexpr std::size_t m = 4, n = 4, ldx = 5, ldz = 6;
    const std::size_t ldy = k + 1;
    std::vector<double> x(ldx * k, -1), y(ldy * n, -1);
    for (std::size_t q = 0; q < k; ++q) {
        for (std::size_t i = 0; i < m; ++i) x[i + q * ldx] = 1 + i + 2 * q;
        for (std::size_t j = 0; j < n; ++j) y[q + j * ldy] = 2 + q + 3 * j;
    }
    std::vector<double> z(ldz * n, -9), ref = z;
    chain::gemm_naive(x.data(), y.data(), ref.data(), m, k, n, ldx, ldy, ldz);
    chain::gemm_blocked_packed(x.data(), y.data(), z.data(), m, k, n, ldx, ldy, ldz, block);
    if (ref[0] <= 0 || z != ref) throw std::runtime_error("serial packed product mismatch");
#ifdef _OPENMP
    for (auto schedule : {"static", "dynamic,1", "guided,2"}) {
        const chain::ParallelConfig config{2, chain::parse_schedule(schedule)};
        z.assign(ldz * n, -9);
        std::size_t parts = 0;
        int team = chain::gemm_parallel_packed(x.data(), y.data(), z.data(), m, k, n,
                                               ldx, ldy, ldz, block, config, &parts);
        if (team <= 0 || parts == 0 || (k == 16 && parts == 1) || z != ref)
            throw std::runtime_error("parallel packed product or split count mismatch");
    }
#endif
}

void check_empty(std::size_t m, std::size_t k, std::size_t n) {
    double z = 37;
    chain::gemm_naive(nullptr, nullptr, &z, m, k, n, 0, 0, 0);
    chain::gemm_blocked_packed(nullptr, nullptr, &z, m, k, n, 0, 0, 0, 0);
#ifdef _OPENMP
    const chain::ParallelConfig config{2, chain::parse_schedule("static")};
    std::size_t parts = 1;
    int team = chain::gemm_parallel_packed(nullptr, nullptr, &z, m, k, n, 0, 0, 0, 0,
                                           config, &parts);
    if (team != 0 || parts != 0) throw std::runtime_error("empty rank reported work");
#endif
    if (z != 37) throw std::runtime_error("empty product wrote to output");
}
}  // namespace

int main() {
    check_product(4, 3);
    check_product(16, 4);
    check_empty(0, 4, 4);
    check_empty(4, 0, 4);
    check_empty(4, 4, 0);
    std::cout << "PASS: rank-local GEMM smoke test\n";
}
#endif  // TEST_MAIN
