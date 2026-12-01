// Test-only adapter: use course files to check all serial implementations externally.
#include "chain.hpp"
#include <iostream>
#include <stdexcept>
int main(int argc, char** argv) {
    try {
        if (argc != 8) throw std::runtime_error("usage: compute_probe naive|blocked A B C D assoc block");
        auto A = chain::read_matrix(argv[2]), B = chain::read_matrix(argv[3]), C = chain::read_matrix(argv[4]);
        auto assoc = chain::parse_association(argv[6]);
        auto block = std::stoull(argv[7]);
        std::string impl = argv[1];
        if (impl != "naive" && impl != "blocked") throw std::runtime_error("invalid test implementation");
        auto D = impl == "naive" ? chain::chain_naive(A,B,C,assoc) : chain::chain_blocked(A,B,C,assoc,block);
        chain::write_matrix(argv[5],D);
        return 0;
    } catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
