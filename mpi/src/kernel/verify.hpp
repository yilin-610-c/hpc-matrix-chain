#ifndef PROJECT2_KERNEL_VERIFY_HPP
#define PROJECT2_KERNEL_VERIFY_HPP

#include "matrix_io.hpp"

#include <iosfwd>

namespace chain {

constexpr long double verification_tolerance = 1e-8L;
constexpr long double verification_safe_epsilon = 1e-30L;

struct VerificationResult {
    long double residual;
    bool passed;
};

// Compare with a reference computed using the SAME chain parenthesization.
// Invalid shapes/storage throw; any NaN or infinity is a verification failure.
VerificationResult verify_result(const Matrix& actual, const Matrix& reference);
void print_verification(std::ostream& output, const VerificationResult& result);

}  // namespace chain

#endif  // PROJECT2_KERNEL_VERIFY_HPP
