#include "chain.hpp"
#include "verify.hpp"

#include <charconv>
#include <string_view>

#include <exception>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
void print_matrix(const chain::Matrix& matrix) {
    for (std::size_t i = 0; i < matrix.rows; ++i) {
        for (std::size_t j = 0; j < matrix.cols; ++j) {
            std::cout << matrix(i, j) << ' ';
        }
        std::cout << '\n';
    }
}
}  // namespace

// Teaching driver only. Final chain_omp will implement the course CLI.
int main(int argc, char** argv) {
    try {
        const char* usage = "usage: chain_demo left|right|auto [--block B] [A B C D]";
        if (argc < 2) throw std::runtime_error(usage);
        const auto requested = chain::parse_association(argv[1]);
        std::size_t block = 0;
        int path_start = 2;
        if (argc > 2 && std::string_view(argv[2]) == "--block") {
            if (argc < 4) throw std::runtime_error("missing block size");
            const std::string_view text(argv[3]);
            const auto parsed = std::from_chars(text.data(), text.data() + text.size(), block);
            if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size() || block == 0) {
                throw std::runtime_error("block size must be a positive integer");
            }
            path_start = 4;
        }
        const bool use_files = argc == path_start + 4;
        if (argc != path_start && !use_files) throw std::runtime_error(usage);
        chain::Matrix A(2, 3), B(3, 2), C(2, 1);
        if (use_files) {
            A = chain::read_matrix(argv[path_start]);
            B = chain::read_matrix(argv[path_start + 1]);
            C = chain::read_matrix(argv[path_start + 2]);
        } else {
            // Listed column by column, as required by Matrix::data.
            A.data = {1, 4, 2, 5, 3, 6};
            B.data = {1, 0, 1, 0, 1, 1};
            C.data = {2, 3};
            std::cout << "A:\n"; print_matrix(A);
            std::cout << "B:\n"; print_matrix(B);
            std::cout << "C:\n"; print_matrix(C);
        }
        const auto D = block == 0 ? chain::chain_naive(A, B, C, requested)
                                  : chain::chain_blocked(A, B, C, requested, block);
        const auto plan = chain::plan_chain(A.rows, A.cols, B.cols, C.cols, requested);
        std::cout << std::setprecision(18)
                  << "requested=" << chain::association_name(requested)
                  << " selected=" << chain::association_name(plan.selected)
                  << " left_flops=" << plan.left_flops
                  << " right_flops=" << plan.right_flops << '\n';
        std::cout << (block == 0 ? "D (serial naive):\n" : "D (serial blocked):\n");
        print_matrix(D);
        if (block != 0) {
            const auto reference = chain::chain_naive(A, B, C, plan.selected);
            const auto verification = chain::verify_result(D, reference);
            chain::print_verification(std::cout, verification);
            if (!verification.passed) return 2;
        }
        if (use_files) {
            chain::write_matrix(argv[path_start + 3], D);
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}
