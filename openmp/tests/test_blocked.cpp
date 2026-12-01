#include "chain.hpp"
#include "gemm.hpp"
#include "verify.hpp"

#include <algorithm>
#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {
int checks = 0;
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
    ++checks;
}
template <class Function>
void rejects(Function function) {
    try { function(); } catch (const std::runtime_error&) { ++checks; return; }
    throw std::runtime_error("invalid argument was accepted");
}
void randomize(chain::Matrix& matrix, std::mt19937& generator) {
    std::uniform_real_distribution<double> distribution(-1.0, 1.0);
    for (double& value : matrix.data) value = distribution(generator);
}
}  // namespace

int main() {
    try {
        const std::vector<std::size_t> blocks = {1, 2, 3, 4, 8, 16,
                                                std::numeric_limits<std::size_t>::max()};
        // Multiple K panels contribute to each element; all axes have remainders.
        chain::Matrix X(7, 5), Y(5, 9);
        std::fill(X.data.begin(), X.data.end(), 1.0);
        std::fill(Y.data.begin(), Y.data.end(), 1.0);
        for (const auto block : blocks) {
            const auto Z = chain::multiply_blocked(X, Y, block);
            require(std::all_of(Z.data.begin(), Z.data.end(), [](double x) { return x == 5; }),
                    "partial sums or remainder elements lost");
        }

        // Padded panel pointers: preserve surrounding entries and overwrite NaNs.
        constexpr double sentinel = -999;
        const double nan = std::numeric_limits<double>::quiet_NaN();
        std::vector<double> x(18, sentinel), y(18, sentinel), z(22, sentinel);
        for (std::size_t q = 0; q < 3; ++q)
            for (std::size_t i = 0; i < 2; ++i) x[1 + i + q * 5] = 1;
        for (std::size_t j = 0; j < 3; ++j)
            for (std::size_t q = 0; q < 3; ++q) y[1 + q + j * 5] = 2;
        const auto old_x = x, old_y = y;
        auto expected = z;
        for (std::size_t j = 0; j < 3; ++j)
            for (std::size_t i = 0; i < 2; ++i) expected[1 + i + j * 7] = 6;
        for (const auto block : blocks) {
            std::fill(z.begin(), z.end(), sentinel);
            for (std::size_t j = 0; j < 3; ++j)
                for (std::size_t i = 0; i < 2; ++i) z[1 + i + j * 7] = nan;
            chain::gemm_blocked(x.data() + 1, y.data() + 1, z.data() + 1,
                                2, 3, 3, 5, 5, 7, block);
            require(z == expected, "padded output not overwritten correctly");
            require(x == old_x && y == old_y, "blocked GEMM modified inputs");
        }

        std::mt19937 generator(3032);
        for (const auto& dims : {std::vector<std::size_t>{1, 1, 1, 1}, {7, 5, 9, 3},
                                {2, 13, 3, 11}, {13, 2, 11, 3}, {8, 8, 8, 8}}) {
            chain::Matrix A(dims[0], dims[1]), B(dims[1], dims[2]), C(dims[2], dims[3]);
            randomize(A, generator); randomize(B, generator); randomize(C, generator);
            for (auto assoc : {chain::Association::left, chain::Association::right,
                               chain::Association::automatic}) {
                const auto selected = chain::plan_chain(A.rows, A.cols, B.cols, C.cols, assoc).selected;
                const auto reference = chain::chain_naive(A, B, C, selected);
                for (const auto block : blocks) {
                    const auto actual = chain::chain_blocked(A, B, C, assoc, block);
                    require(chain::verify_result(actual, reference).passed,
                            "random blocked chain failed same-association reference");
                }
            }
        }

        chain::Matrix zero(2, 1), actual(2, 1), reference(2, 1);
        require(chain::verify_result(zero, zero).passed, "zero reference must be safe");
        reference.data = {3, 4}; actual.data = {6, 8};
        const auto wrong = chain::verify_result(actual, reference);
        require(!wrong.passed && std::fabs(wrong.residual - 1.0L) < 1e-15L,
                "known relative residual must equal one");
        const auto zero_ref = chain::verify_result(reference, zero);
        require(!zero_ref.passed && std::fabs(zero_ref.residual / 5e30L - 1) < 1e-15L,
                "safe epsilon missing from zero-reference denominator");
        actual = reference; actual.data[0] += 1e-9;
        require(chain::verify_result(actual, reference).passed, "small error must pass");
        actual = reference; actual.data[0] += 1e-5;
        require(!chain::verify_result(actual, reference).passed, "large error must fail");
        actual.data[0] = nan;
        require(!chain::verify_result(actual, reference).passed, "NaN must fail");
        actual = reference; reference.data[0] = std::numeric_limits<double>::infinity();
        require(!chain::verify_result(actual, reference).passed, "infinite reference must fail");
        // Squaring these in double would overflow/underflow.
        reference.data = {1e300, -1e300}; actual.data = {2e300, -2e300};
        const auto large = chain::verify_result(actual, reference);
        require(!large.passed && std::fabs(large.residual - 1) < 1e-15L, "large norm failed");
        reference.data = {1e-300, 0}; actual = reference;
        require(chain::verify_result(actual, reference).residual == 0, "tiny norm failed");
        std::ostringstream output;
        chain::print_verification(output, chain::verify_result(zero, zero));
        chain::print_verification(output, wrong);
        require(output.str().find("VERIFY_OK r=") == 0 &&
                output.str().find("VERIFY_FAIL r=") != std::string::npos, "verification format failed");

        rejects([&] { chain::multiply_blocked(X, Y, 0); });
        rejects([&] { chain::multiply_blocked(X, X, 2); });
        rejects([&] { chain::chain_blocked(X, Y, Y, chain::Association::left, 2); });
        rejects([&] { chain::chain_blocked(X, Y, zero, chain::Association::left, 0); });
        rejects([&] { chain::verify_result(X, Y); });
        rejects([&] { chain::gemm_blocked(nullptr, y.data(), z.data(), 2, 3, 3, 5, 5, 7, 2); });
        rejects([&] { chain::gemm_blocked(x.data(), y.data(), z.data(), 2, 3, 3, 1, 5, 7, 2); });
        rejects([&] { chain::gemm_blocked(x.data(), y.data(), z.data(), 0, 3, 3, 5, 5, 7, 2); });
        std::cout << "PASS: " << checks << " blocked GEMM/verification checks\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
