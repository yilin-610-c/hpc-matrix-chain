#ifndef PROJECT2_KERNEL_MATRIX_IO_HPP
#define PROJECT2_KERNEL_MATRIX_IO_HPP

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace chain {

// Default insertion leaves scalar storage untouched; value insertion still initializes it.
template <class T>
struct DefaultInitAllocator : std::allocator<T> {
    using value_type = T;
    template <class U> struct rebind { using other = DefaultInitAllocator<U>; };
    DefaultInitAllocator() = default;
    template <class U> DefaultInitAllocator(const DefaultInitAllocator<U>&) noexcept {}

    T* allocate(std::size_t count) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::bad_array_new_length();
        return static_cast<T*>(::operator new(count * sizeof(T), alignment));
    }
    void deallocate(T* p, std::size_t) noexcept { ::operator delete(p, alignment); }

    template <class U> void construct(U* p) { ::new (static_cast<void*>(p)) U; }
    template <class U, class... Args> void construct(U* p, Args&&... args) {
        ::new (static_cast<void*>(p)) U(std::forward<Args>(args)...);
    }
private:
    static constexpr auto alignment = std::align_val_t(alignof(T) > 64 ? alignof(T) : 64);
};

struct Uninitialized {};

// An owning, column-major matrix. Indices passed to operator() must be in range.
struct Matrix {
    std::size_t rows;
    std::size_t cols;
    std::vector<double, DefaultInitAllocator<double>> data;

    Matrix(std::size_t rows, std::size_t cols);
    Matrix(std::size_t rows, std::size_t cols, Uninitialized);

    double& operator()(std::size_t i, std::size_t j) {
        return data[i + j * rows];
    }
    const double& operator()(std::size_t i, std::size_t j) const {
        return data[i + j * rows];
    }
};

// Throws std::runtime_error on invalid files or I/O errors.
Matrix read_matrix(const std::string& path);
void write_matrix(const std::string& path, const Matrix& matrix);
std::uint64_t matrix_checksum(const Matrix& matrix);

}  // namespace chain

#endif  // PROJECT2_KERNEL_MATRIX_IO_HPP
