#ifndef PROJECT2_KERNEL_KERNEL_TILES_HPP
#define PROJECT2_KERNEL_KERNEL_TILES_HPP

#include <cstddef>

namespace chain {
namespace detail {

// Both functions are selected by their caller before entering the tile loop.
// Each output element sees reduction indices in increasing q order.
inline void update_panel_original(const double* __restrict__ X,
                                    const double* __restrict__ Y, double* __restrict__ Z,
                                  std::size_t ldx, std::size_t ldy, std::size_t ldz,
                                  std::size_t i0, std::size_t i_end,
                                  std::size_t j0, std::size_t j_end,
                                  std::size_t q0, std::size_t q_end) {
    for (std::size_t j = j0; j < j_end; ++j) {
        for (std::size_t i = i0; i < i_end; ++i) {
            double acc = Z[i + j * ldz];
            for (std::size_t q = q0; q < q_end; ++q) {
                acc += X[i + q * ldx] * Y[q + j * ldy];
            }
            Z[i + j * ldz] = acc;
        }
    }
}

inline void update_panel_contiguous(const double* __restrict__ X,
                                    const double* __restrict__ Y, double* __restrict__ Z,
                                    std::size_t ldx, std::size_t ldy, std::size_t ldz,
                                    std::size_t i0, std::size_t i_end,
                                    std::size_t j0, std::size_t j_end,
                                    std::size_t q0, std::size_t q_end) {
    for (std::size_t j = j0; j < j_end; ++j) {
        for (std::size_t q = q0; q < q_end; ++q) {
            const double y = Y[q + j * ldy];
            for (std::size_t i = i0; i < i_end; ++i) {
                Z[i + j * ldz] += X[i + q * ldx] * y;
            }
        }
    }
}

}  // namespace detail
}  // namespace chain

#endif  // PROJECT2_KERNEL_KERNEL_TILES_HPP
