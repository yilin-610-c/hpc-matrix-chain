#include "verify.hpp"
#include "gemm.hpp"

#include <cmath>
#include <iomanip>
#include <limits>
#include <ostream>
#include <sstream>
#include <stdexcept>

namespace chain {

VerificationResult verify_result(const Matrix& actual, const Matrix& reference) {
    validate_matrix(actual);
    validate_matrix(reference);
    if (actual.rows != reference.rows || actual.cols != reference.cols) {
        throw std::runtime_error("verification requires identical matrix dimensions");
    }
    long double difference_norm = 0.0L;
    long double reference_norm = 0.0L;
    for (std::size_t i = 0; i < actual.data.size(); ++i) {
        // Widen BEFORE subtraction; do not form squares in double precision.
        const long double a = actual.data[i];
        const long double b = reference.data[i];
        if (!std::isfinite(a) || !std::isfinite(b)) {
            return {std::numeric_limits<long double>::infinity(), false};
        }
        // hypot(s, x) = sqrt(s*s + x*x), with safe internal scaling.
        difference_norm = std::hypot(difference_norm, a - b);
        reference_norm = std::hypot(reference_norm, b);
    }
    if (!std::isfinite(difference_norm) || !std::isfinite(reference_norm)) {
        return {std::numeric_limits<long double>::infinity(), false};
    }
    const long double residual = difference_norm / (reference_norm + verification_safe_epsilon);
    return {residual, std::isfinite(residual) && residual < verification_tolerance};
}

void print_verification(std::ostream& output, const VerificationResult& result) {
    // Format locally without changing the caller's stream precision or flags.
    std::ostringstream line;
    line << (result.passed ? "VERIFY_OK" : "VERIFY_FAIL")
         << " r=" << std::scientific << std::setprecision(17) << result.residual << '\n';
    output << line.str();
}

}  // namespace chain
