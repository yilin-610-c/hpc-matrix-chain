#include "matrix.hpp"

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string>

// A learning/test driver, not the final chain_omp command-line interface.
int main(int argc, char** argv) {
    try {
        if (argc == 3 && std::string(argv[1]) == "demo") {
            chain::Matrix matrix(2, 3);
            for (std::size_t i = 0; i < matrix.rows; ++i) {
                for (std::size_t j = 0; j < matrix.cols; ++j) {
                    matrix(i, j) = static_cast<double>(1 + i * matrix.cols + j);
                }
            }
            chain::write_matrix(argv[2], matrix);
            std::cout << "logical matrix:\n";
            for (std::size_t i = 0; i < matrix.rows; ++i) {
                for (std::size_t j = 0; j < matrix.cols; ++j) {
                    std::cout << matrix(i, j) << ' ';
                }
                std::cout << '\n';
            }
            std::cout << "column-major payload:";
            for (double value : matrix.data) {
                std::cout << ' ' << value;
            }
            std::cout << '\n';
        } else if ((argc == 3 || argc == 4) && std::string(argv[1]) == "read") {
            const auto matrix = chain::read_matrix(argv[2]);
            std::cout << "READ_OK rows=" << matrix.rows << " cols=" << matrix.cols
                      << " checksum=" << chain::matrix_checksum(matrix) << '\n';
            if (argc == 4) {
                chain::write_matrix(argv[3], matrix);
            }
        } else {
            throw std::runtime_error("usage: io_probe demo OUTPUT | read INPUT [OUTPUT]");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}
