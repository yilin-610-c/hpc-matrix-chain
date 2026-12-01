#include "chain.hpp"
#include "gemm.hpp"

#include <algorithm>
#include <exception>
#include <iostream>
#include <limits>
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
    throw std::runtime_error("expected invalid input to be rejected");
}
}  // namespace

int main() {
    try {
        chain::Matrix A(2, 3), B(3, 2), C(2, 1);
        require(std::all_of(A.data.begin(), A.data.end(), [](double x) { return x == 0.0; }),
                "default Matrix must remain zero initialized");
        chain::Matrix filled(2, 3, chain::Uninitialized{});
        std::fill(filled.data.begin(), filled.data.end(), 7.0);
        const auto copied = filled;
        require(copied.data == filled.data, "uninitialized storage must support copying after filling");
        A.data = {1, 4, 2, 5, 3, 6};
        B.data = {1, 0, 1, 0, 1, 1};
        C.data = {2, 3};
        require(chain::multiply_naive(A, B).data == decltype(A.data)({4, 10, 5, 11}),
                "known non-square product failed");
        for (auto assoc : {chain::Association::left, chain::Association::right,
                           chain::Association::automatic}) {
            require(chain::chain_naive(A, B, C, assoc).data == decltype(A.data)({23, 53}),
                    "known chain product failed");
        }
        const auto plan = chain::plan_chain(2, 3, 2, 1, chain::Association::automatic);
        require(plan.selected == chain::Association::right &&
                plan.left_flops == 32 && plan.right_flops == 24, "demo FLOPs failed");
        require(chain::plan_chain(3, 2, 3, 2, chain::Association::automatic).selected ==
                chain::Association::right, "right selection failed");
        require(chain::plan_chain(2, 3, 2, 3, chain::Association::automatic).selected ==
                chain::Association::left, "left selection failed");
        require(chain::plan_chain(7, 7, 7, 7, chain::Association::automatic).selected ==
                chain::Association::right, "equal FLOPs must select right");
        require(chain::plan_chain(2, 3, 2, 1, chain::Association::left).selected ==
                chain::Association::left, "forced left ignored");
        // The two integer costs differ by only 4*q, despite being O(q^3).
        // Floating comparison may round them equal. This needs no huge matrix.
        const auto q = std::numeric_limits<std::size_t>::max() / 2;
        require(chain::plan_chain(q, q - 1, q, q + 1, chain::Association::automatic).selected ==
                chain::Association::right, "large near-equal right choice failed");
        require(chain::plan_chain(q - 1, q, q + 1, q, chain::Association::automatic).selected ==
                chain::Association::left, "large near-equal left choice failed");
        const auto max = std::numeric_limits<std::size_t>::max();
        require(chain::plan_chain(max, max, max, max, chain::Association::automatic).selected ==
                chain::Association::right, "maximum dimensions overflowed planning");

        // Padded columns and a panel beginning one element inside each buffer.
        // Non-output locations must remain untouched; old Z must be overwritten.
        constexpr double sentinel = -999;
        std::vector<double> x(15, sentinel), y(11, sentinel), z(13, sentinel);
        for (std::size_t j = 0; j < 3; ++j)
            for (std::size_t i = 0; i < 2; ++i) x[1 + i + j * 4] = A(i, j);
        for (std::size_t j = 0; j < 2; ++j)
            for (std::size_t i = 0; i < 3; ++i) y[1 + i + j * 5] = B(i, j);
        const auto x_before = x, y_before = y;
        auto expected = z;
        expected[1] = 4; expected[2] = 10; expected[7] = 5; expected[8] = 11;
        chain::gemm_naive(x.data() + 1, y.data() + 1, z.data() + 1, 2, 3, 2, 4, 5, 6);
        require(z == expected, "panel stride or output overwrite failed");
        require(x == x_before && y == y_before, "GEMM changed its inputs");

        chain::Matrix zero(3, 1);
        require(chain::multiply_naive(A, zero).data == decltype(A.data)({0, 0}),
                "zero product failed");
        rejects([&] { chain::multiply_naive(A, A); });
        rejects([&] { chain::chain_naive(A, A, C, chain::Association::left); });
        rejects([&] { chain::chain_naive(A, B, B, chain::Association::right); });
        rejects([&] { chain::gemm_naive(x.data(), y.data(), z.data(), 2, 3, 2, 1, 5, 6); });
        rejects([&] { chain::gemm_naive(nullptr, y.data(), z.data(), 2, 3, 2, 4, 5, 6); });
        rejects([&] { chain::plan_chain(0, 2, 3, 4, chain::Association::automatic); });
        rejects([&] { chain::parse_association("invalid"); });
        A.data.pop_back();
        rejects([&] { chain::multiply_naive(A, B); });
        std::cout << "PASS: " << checks << " GEMM/chain checks\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
