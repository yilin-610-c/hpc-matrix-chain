#include "gemm.hpp"
#include "parallel.hpp"
#include "packed_kernel.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
#include <omp.h>

namespace {
int checks = 0;
constexpr double sentinel = -12345.0;

void check_buffers() {
    const auto require = [](bool ok, const char* message) {
        if (!ok) throw std::runtime_error(message);
        ++checks;
    };
    chain::detail::PackedBuffers buffers;
    buffers.allocate(64, 64, 64, 64);
    auto* initial = buffers.a;
    const auto initial_capacity = buffers.capacity;
    buffers.allocate(8, 8, 256, 128);
    require(buffers.a == initial && buffers.capacity == initial_capacity, "smaller request replaced packing storage");
    require(buffers.b > buffers.a && buffers.b < buffers.a + buffers.capacity, "changed panel layout exceeds storage");
    require(reinterpret_cast<std::uintptr_t>(buffers.b) % 64 == 0, "right panel lost alignment");
    buffers.allocate(256, 256, 256, 256);
    require(buffers.capacity > initial_capacity, "larger request did not grow storage");
    auto* grown = buffers.a;
    auto* old_b = buffers.b;
    const auto grown_capacity = buffers.capacity;
    bool rejected = false;
    const auto huge = std::numeric_limits<std::size_t>::max();
    try { buffers.allocate(huge, huge, huge, huge); }
    catch (const std::length_error&) { rejected = true; }
    require(rejected && buffers.a == grown && buffers.b == old_b && buffers.capacity == grown_capacity,
            "failed growth changed the previous buffer");
    buffers.allocate(1, 1, 1, 1);
    require(buffers.a == grown && buffers.capacity == grown_capacity, "packing storage shrank");
    std::uintptr_t addresses[4]{};
    bool repeated[4]{};
    #pragma omp parallel num_threads(4) default(none) shared(addresses, repeated)
    {
        const int thread = omp_get_thread_num();
        auto& local = chain::detail::thread_packed_buffers();
        local.allocate(64, 64, 64, 64);
        addresses[thread] = reinterpret_cast<std::uintptr_t>(local.a);
        auto& again = chain::detail::thread_packed_buffers();
        again.allocate(1, 1, 1, 1);
        repeated[thread] = &local == &again && addresses[thread] == reinterpret_cast<std::uintptr_t>(again.a);
    }
    for (int i = 0; i < 4; ++i) {
        require(addresses[i] != 0 && repeated[i], "thread-local storage was not reused");
        for (int j = 0; j < i; ++j) require(addresses[i] != addresses[j], "threads share packing storage");
    }
}

void check_case(std::size_t M, std::size_t K, std::size_t N, std::size_t block, bool integer) {
    const auto ldx = M + 3, ldy = K + 5, ldz = M + 7;
    std::vector<double> x(2 + ldx * K, sentinel), y(2 + ldy * N, sentinel);
    std::vector<double> expected(2 + ldz * N, sentinel), z = expected;
    double* X = x.data() + 1;
    double* Y = y.data() + 1;
    double* Z = z.data() + 1;
    std::mt19937 generator(3032);
    std::uniform_real_distribution<double> distribution(-1.0, 1.0);
    const auto value = [&]() {
        return integer ? static_cast<double>(static_cast<int>(generator() % 7) - 3)
                       : distribution(generator);
    };
    for (std::size_t q = 0; q < K; ++q)
        for (std::size_t i = 0; i < M; ++i) X[i + q * ldx] = value();
    for (std::size_t j = 0; j < N; ++j)
        for (std::size_t q = 0; q < K; ++q) Y[q + j * ldy] = value();
    const auto old_x = x, old_y = y;
    for (std::size_t j = 0; j < N; ++j)
        for (std::size_t i = 0; i < M; ++i) {
            long double sum = 0;
            for (std::size_t q = 0; q < K; ++q)
                sum += static_cast<long double>(X[i + q * ldx]) * Y[q + j * ldy];
            expected[1 + i + j * ldz] = static_cast<double>(sum);
        }
    std::vector<double> serial;
    for (int threads : {0, 3}) {
        std::fill(z.begin(), z.end(), sentinel);
        for (std::size_t j = 0; j < N; ++j)
            std::fill_n(Z + j * ldz, M, std::numeric_limits<double>::quiet_NaN());
        if (threads == 0) {
            chain::gemm_blocked_packed(X, Y, Z, M, K, N, ldx, ldy, ldz, block);
            serial = z;
        } else {
            const chain::ParallelConfig config{threads, {chain::ScheduleKind::dynamic, 1}, chain::SplitMode::off};
            if (chain::gemm_parallel_packed(X, Y, Z, M, K, N, ldx, ldy, ldz, block, config) != threads)
                throw std::runtime_error("packed ignored requested team");
            if (std::memcmp(z.data(), serial.data(), z.size() * sizeof(double)) != 0)
                throw std::runtime_error("padded packed serial/OMP bit mismatch");
        }
        long double error = 0, norm = 0;
        for (std::size_t index = 0; index < z.size(); ++index) {
            const bool logical = index >= 1 && index < 1 + ldz * N && (index - 1) % ldz < M;
            if (!logical) {
                if (z[index] != sentinel) throw std::runtime_error("packed changed output padding");
            } else {
                if (!std::isfinite(z[index])) throw std::runtime_error("packed left nonfinite output");
                if (integer && z[index] != expected[index]) throw std::runtime_error("inexact integer product");
                const long double diff = static_cast<long double>(z[index]) - expected[index];
                error += diff * diff;
                norm += static_cast<long double>(expected[index]) * expected[index];
            }
        }
        if (std::sqrt(error / (norm == 0 ? 1 : norm)) >= 1e-12L)
            throw std::runtime_error("packed differs from long-double triple-loop oracle");
        if (x != old_x || y != old_y) throw std::runtime_error("packed changed inputs");
        ++checks;
    }
}

template <class Function>
void rejects(Function f) {
    try { f(); } catch (const std::runtime_error&) { ++checks; return; }
    throw std::runtime_error("invalid packed GEMM was accepted");
}
}  // namespace

int main() {
    try {
        check_buffers();
        const auto mr = chain::detail::packed_mr, nr = chain::detail::packed_nr;
        for (std::size_t block : {1, 5, 7, 8, 11, 16, 32})
            for (std::size_t K : {block - 1, block, block + 1, 2 * block + 3}) {
                if (K == 0) continue;
                for (bool integer : {false, true}) {
                    check_case(mr + 1, K, nr + 1, block, integer);
                    check_case(2 * mr - 1, K, 2 * nr + 3, block, integer);
                    check_case(1, K, 1, block, integer);
                    check_case(1, K, nr + 1, block, integer);
                    check_case(mr + 1, K, 1, block, integer);
                }
            }
        check_case(1, 1, 1, 1, true);
        check_case(3, 5, 7, 128, false);
        check_case(3, 5, 7, std::numeric_limits<std::size_t>::max(), true);
        double x = 1, y = 2, z = sentinel;
        rejects([&] { chain::gemm_blocked_packed(&x, &y, &z, 1, 1, 1, 1, 1, 1, 0); });
        rejects([&] { chain::gemm_blocked_packed(nullptr, &y, &z, 1, 1, 1, 1, 1, 1, 1); });
        rejects([&] { chain::gemm_blocked_packed(&x, &y, &z, 1, 1, 1, 0, 1, 1, 1); });
        rejects([&] { chain::gemm_blocked_packed(&x, &y, &z, 0, 1, 1, 1, 1, 1, 1); });
        rejects([&] { chain::gemm_blocked_packed(&x, &y, &z, 1, 2, 1,
                     std::numeric_limits<std::size_t>::max(), 2, 1, 1); });
        const chain::ParallelConfig config{3, {chain::ScheduleKind::guided, 2}};
        rejects([&] { chain::gemm_parallel_packed(&x, &y, &z, 1, 1, 1, 1, 1, 1, 0, config); });
        rejects([&] { chain::gemm_parallel_packed(&x, nullptr, &z, 1, 1, 1, 1, 1, 1, 1, config); });
        rejects([&] { chain::gemm_parallel_packed(&x, &y, &z, 1, 1, 1, 1, 1, 0, 1, config); });
        if (z != sentinel) throw std::runtime_error("invalid call modified output");
        std::cout << "PASS: " << checks << " packed stride/remainder/panel/oracle checks\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
