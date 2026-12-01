#include "parallel.hpp"

#include <iostream>
#include <limits>
#include <stdexcept>

int main() {
    try {
        const auto huge = std::numeric_limits<std::size_t>::max();
        struct Case {
            const char* name;
            std::size_t tiles, panels;
            int threads;
            std::size_t rows, cols, expected;
        };
        const Case cases[] = {
            {"b1024 B192 32T", 36, 6, 32, 1024, 1024, 3},
            {"b1024 B192 64T", 36, 6, 64, 1024, 1024, 3},
            {"b1024 B192 16T", 36, 6, 16, 1024, 1024, 2},
            {"limited B128 first", 11, 11, 8, 1408, 40, 2},
            {"irregular B192 first", 9, 4, 8, 517, 389, 2},
            {"h-right B192 first", 1, 6, 8, 96, 72, 6},
            {"odd team below half", 2, 3, 5, 1, 1, 2},
            {"odd team above half", 3, 3, 5, 1, 1, 1},
            {"half team two panels", 4, 2, 8, 1, 1, 1},
            {"h-right first", 1, 9, 8, 96, 72, 5},
            {"irregular first", 20, 6, 8, 517, 389, 2},
            {"irregular second", 28, 5, 8, 801, 389, 1},
            {"balanced1536", 64, 8, 8, 1536, 1536, 1},
            {"one thread", 1, 9, 1, 96, 72, 1},
            {"one thread huge", huge, huge, 1, huge, huge, 1},
            {"one panel", 1, 1, 8, 96, 72, 1},
            {"one panel huge team", huge, 1, std::numeric_limits<int>::max(), 1, 1, 1},
            {"two panels", 1, 2, 8, 1, 1, 2},
            {"three panels", 1, 3, 8, 1, 1, 3},
            {"even panels", 1, 16, 8, 1, 1, 8},
            {"lowest optimum tie", 1, 9, 8, 1, 1, 5},
            {"threshold reached", 9, 8, 8, 1, 1, 4},
            {"four parts", 6, 8, 8, 1, 1, 4},
            {"exact memory cap", 1, 9, 8, 4096, 2048, 5},
            {"two extra planes", 1, 9, 8, 4096, 4096, 3},
            {"one extra plane", 1, 9, 8, 4096, 8192, 2},
            {"plane exceeds cap", 1, 9, 8, 4096, 8193, 1},
            {"clamp chosen plan", 6, 8, 8, 4096, 4096, 3},
            {"element product overflow", 1, 9, 8, huge, 2, 1},
            {"byte product overflow", 1, 9, 8, huge / 4, 1, 1},
            {"tile product overflow", huge, 9, 8, 1, 1, 1},
            {"panel ceil overflow", 1, huge, 2, 1, 1, 2},
        };
        int checks = 0;
        for (const auto& c : cases) {
            const auto actual = chain::choose_split_parts(c.tiles, c.panels, c.threads, c.rows, c.cols);
            if (actual != c.expected) {
                std::cerr << c.name << ": expected " << c.expected << ", got " << actual << '\n';
                return 1;
            }
            ++checks;
        }
        for (const auto& c : {Case{"zero tiles", 0, 9, 8, 96, 72, 0},
                              Case{"zero panels", 1, 0, 8, 96, 72, 0},
                              Case{"zero threads", 1, 9, 0, 96, 72, 0},
                              Case{"negative threads", 1, 9, -1, 96, 72, 0},
                              Case{"zero rows", 1, 9, 8, 0, 72, 0},
                              Case{"zero cols", 1, 9, 8, 96, 0, 0}}) {
            bool rejected = false;
            try { (void)chain::choose_split_parts(c.tiles, c.panels, c.threads, c.rows, c.cols); }
            catch (const std::runtime_error&) { rejected = true; }
            if (!rejected) throw std::runtime_error(c.name);
            ++checks;
        }
        std::cout << "PASS: " << checks << " split planner table/memory/overflow checks\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
