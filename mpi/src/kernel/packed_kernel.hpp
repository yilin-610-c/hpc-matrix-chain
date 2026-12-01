#ifndef PROJECT2_KERNEL_PACKED_KERNEL_HPP
#define PROJECT2_KERNEL_PACKED_KERNEL_HPP

#include <algorithm>
#include <cstddef>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>

namespace chain {
namespace detail {

#if defined(__AVX512F__)
constexpr std::size_t packed_mr = 16, packed_nr = 6;
#elif defined(__AVX2__)
constexpr std::size_t packed_mr = 8, packed_nr = 6;
#else
constexpr std::size_t packed_mr = 4, packed_nr = 4;
#endif

struct AlignedDelete {
    void operator()(double* p) const noexcept {
        ::operator delete[](p, std::align_val_t(64));
    }
};

struct PackedBuffers {
    std::unique_ptr<double[], AlignedDelete> storage;
    double* a = nullptr;
    double* b = nullptr;
    std::size_t capacity = 0;

    void allocate(std::size_t M, std::size_t K, std::size_t N, std::size_t block) {
        const auto limit = std::numeric_limits<std::size_t>::max() / sizeof(double);
        const auto depth = std::min(block, K);
        const auto count = [=](std::size_t extent, std::size_t width) {
            const auto groups = 1 + (std::min(block, extent) - 1) / width;
            if (groups > limit / width / depth)
                throw std::length_error("packed panel exceeds addressable storage");
            return groups * width * depth;
        };
        auto ac = count(M, packed_mr);
        const auto bc = count(N, packed_nr);
        if (ac > limit - 7) throw std::length_error("packed panel size overflow");
        ac = (ac + 7) / 8 * 8;
        if (bc > limit - ac) throw std::length_error("packed buffer size overflow");
        if (ac + bc > capacity) {
            storage.reset(new (std::align_val_t(64)) double[ac + bc]);
            capacity = ac + bc;
        }
        a = storage.get();
        b = a + ac;
    }
};

inline PackedBuffers& thread_packed_buffers() {
    thread_local PackedBuffers buffers;
    return buffers;
}

inline void pack_left(const double* __restrict__ X, std::size_t ldx,
                      std::size_t i0, std::size_t rows, std::size_t q0,
                      std::size_t depth, double* __restrict__ out) {
    for (std::size_t ip = 0; ip < rows; ip += packed_mr) {
        const auto mr = std::min(packed_mr, rows - ip);
        for (std::size_t q = 0; q < depth; ++q) {
            const double* src = X + i0 + ip + (q0 + q) * ldx;
            for (std::size_t i = 0; i < packed_mr; ++i)
                *out++ = i < mr ? src[i] : 0.0;
        }
    }
}

inline void pack_right(const double* __restrict__ Y, std::size_t ldy,
                       std::size_t j0, std::size_t cols, std::size_t q0,
                       std::size_t depth, double* __restrict__ out) {
    for (std::size_t jp = 0; jp < cols; jp += packed_nr) {
        const auto nr = std::min(packed_nr, cols - jp);
        for (std::size_t q = 0; q < depth; ++q)
            for (std::size_t j = 0; j < packed_nr; ++j)
                *out++ = j < nr ? Y[q0 + q + (j0 + jp + j) * ldy] : 0.0;
    }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
inline void packed_microkernel(std::size_t depth, const double* __restrict__ a,
                               const double* __restrict__ b, double* __restrict__ Z,
                               std::size_t ldz, std::size_t mr, std::size_t nr) {
    double acc[packed_nr][packed_mr]{};
    for (std::size_t q = 0; q < depth; ++q) {
        #pragma GCC unroll 8
        for (std::size_t j = 0; j < packed_nr; ++j) {
            const double y = b[q * packed_nr + j];
            #pragma omp simd
            for (std::size_t i = 0; i < packed_mr; ++i)
                acc[j][i] += a[q * packed_mr + i] * y;
        }
    }
    if (mr == packed_mr && nr == packed_nr) {
        for (std::size_t j = 0; j < packed_nr; ++j) {
            #pragma omp simd
            for (std::size_t i = 0; i < packed_mr; ++i)
                Z[i + j * ldz] += acc[j][i];
        }
    } else {
        for (std::size_t j = 0; j < nr; ++j)
            for (std::size_t i = 0; i < mr; ++i)
                Z[i + j * ldz] += acc[j][i];
    }
}

// One owner initializes the logical tile and retains it across all K panels.
inline void compute_packed_tile(const double* __restrict__ X, const double* __restrict__ Y,
                                double* __restrict__ Z, std::size_t ldx, std::size_t ldy,
                                std::size_t ldz, std::size_t i0, std::size_t ie,
                                std::size_t j0, std::size_t je, std::size_t q_begin,
                                std::size_t q_end, std::size_t block, PackedBuffers& buffers,
                                bool clear) {
    const auto rows = ie - i0, cols = je - j0;
    if (clear)
        for (std::size_t j = j0; j < je; ++j)
            std::fill_n(Z + i0 + j * ldz, rows, 0.0);
    for (std::size_t q0 = q_begin; q0 < q_end;) {
        const auto depth = std::min(block, q_end - q0);
        pack_left(X, ldx, i0, rows, q0, depth, buffers.a);
        pack_right(Y, ldy, j0, cols, q0, depth, buffers.b);
        for (std::size_t jp = 0; jp < cols; jp += packed_nr)
            for (std::size_t ip = 0; ip < rows; ip += packed_mr)
                packed_microkernel(depth, buffers.a + ip * depth, buffers.b + jp * depth,
                                   Z + i0 + ip + (j0 + jp) * ldz, ldz,
                                   std::min(packed_mr, rows - ip), std::min(packed_nr, cols - jp));
        q0 += depth;
    }
}

inline void compute_packed_tile(const double* __restrict__ X, const double* __restrict__ Y,
                                double* __restrict__ Z, std::size_t ldx, std::size_t ldy,
                                std::size_t ldz, std::size_t i0, std::size_t ie,
                                std::size_t j0, std::size_t je, std::size_t K,
                                std::size_t block, PackedBuffers& buffers) {
    compute_packed_tile(X, Y, Z, ldx, ldy, ldz, i0, ie, j0, je, 0, K, block, buffers, true);
}

}  // namespace detail
}  // namespace chain

#endif  // PROJECT2_KERNEL_PACKED_KERNEL_HPP
