#include "matrix.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
int checks = 0;
void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
    ++checks;
}
void aligned(const chain::Matrix& matrix) {
    require(reinterpret_cast<std::uintptr_t>(matrix.data.data()) % 64 == 0,
            "matrix storage is not cache-line aligned");
}
}

int main() {
    try {
        for (std::size_t rows : {1, 7, 8, 17, 64, 65}) {
            chain::Matrix zero(rows, 13);
            aligned(zero);
            require(std::all_of(zero.data.begin(), zero.data.end(), [](double v) { return v == 0; }),
                    "value-initialized matrix contains nonzero data");
            chain::Matrix filled(rows, 13, chain::Uninitialized{});
            aligned(filled);
            std::fill(filled.data.begin(), filled.data.end(), 7.0);
            auto copy = filled;
            aligned(copy);
            require(copy.data == filled.data, "copy changed matrix values");
            auto moved = std::move(copy);
            aligned(moved);
            require(moved.data == filled.data, "move changed matrix values");
            moved.data.reserve(moved.data.size() * 3);
            aligned(moved);
            require(moved.data == filled.data, "reallocation changed matrix values");
            zero = moved;
            aligned(zero);
            require(zero.data == filled.data, "assignment changed matrix values");
        }
        chain::DefaultInitAllocator<double> allocator;
        bool rejected = false;
        try {
            auto* p = allocator.allocate(std::numeric_limits<std::size_t>::max() / sizeof(double) + 1);
            allocator.deallocate(p, 0);
        } catch (const std::bad_array_new_length&) { rejected = true; }
        require(rejected, "allocator accepted an overflowing byte count");
        std::cout << "PASS: " << checks << " matrix alignment/initialization/copy/move/overflow checks\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
