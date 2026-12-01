#include "matrix_io.hpp"

#include <algorithm> //std::min
#include <array> //std::array
#include <cmath> //std::isfinite
#include <cstring> //std::memcpy, std::memcmp
#include <fstream> //std::ifstream, std::ofstream
#include <limits> //std::numeric_limits
#include <stdexcept> //std::runtime_error

namespace chain {
namespace {

// Require an eight-byte double with the expected floating-point representation.
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
              "The course format requires IEEE-754 binary64 doubles");
constexpr std::uint64_t header_size = 40;
constexpr std::size_t buffer_bytes = 65536; // Use a 64 KiB temporary buffer for reads and writes.

// Check BEFORE multiplying: even an invalid header must not overflow our sizes.
std::size_t checked_count(std::uint64_t rows, std::uint64_t cols) {
    if (rows == 0 || cols == 0) {
        throw std::runtime_error("matrix dimensions must be positive");
    }
    //40+8*rows*cols <= 2^64-1
    const auto file_limit = (std::numeric_limits<std::uint64_t>::max() - header_size) / 8;
    if (rows > file_limit / cols) {
        throw std::runtime_error("matrix dimensions overflow the file size");
    }
    const auto count = rows * cols;
    if (count > std::numeric_limits<std::size_t>::max() / sizeof(double) ||
        count > std::vector<double>().max_size()) {
        throw std::runtime_error("matrix is too large for this platform");
    }
    return static_cast<std::size_t>(count);
}

// Decode/encode bytes explicitly; neither host byte order nor struct padding
// should determine the on-disk representation.
// little-endian: the least significant byte is stored first.
// Decode bytes into an integer.
std::uint64_t load_le(const unsigned char* bytes, std::size_t width) {
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < width; ++i) {
        value |= static_cast<std::uint64_t>(bytes[i]) << (8 * i);
    }
    return value;
}

// Encode an integer as bytes.
void store_le(unsigned char* bytes, std::uint64_t value, std::size_t width) {
    for (std::size_t i = 0; i < width; ++i) {
        bytes[i] = static_cast<unsigned char>(value >> (8 * i));
    }
}

std::uint64_t double_bits(const double& value) {
    std::uint64_t bits;
    // Copy the representation; static_cast<uint64_t>(value) would change it.
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

}  // namespace

Matrix::Matrix(std::size_t row_count, std::size_t col_count)
    : rows(row_count), cols(col_count), data(checked_count(rows, cols), 0.0) {}

Matrix::Matrix(std::size_t row_count, std::size_t col_count, Uninitialized)
    : rows(row_count), cols(col_count), data(checked_count(rows, cols)) {}

std::uint64_t matrix_checksum(const Matrix& matrix) {
    std::uint64_t checksum = 0;
    for (const double& value : matrix.data) {
        checksum ^= double_bits(value);
    }
    return checksum;
}

Matrix read_matrix(const std::string& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error(path + ": cannot open input file");
    }
    std::array<unsigned char, header_size> header{};
    if (!input.read(reinterpret_cast<char*>(header.data()), header.size())) {
        throw std::runtime_error(path + ": truncated matrix header");
    }
    if (std::memcmp(header.data(), "DSAA3032", 8) != 0) {
        throw std::runtime_error(path + ": invalid magic");
    }
    if (load_le(header.data() + 8, 4) != 1) {
        throw std::runtime_error(path + ": unsupported version");
    }
    if (load_le(header.data() + 12, 4) != 1) {
        throw std::runtime_error(path + ": flags must be exactly 1 (column-major)");
    }
    const auto rows = load_le(header.data() + 16, 8);
    const auto cols = load_le(header.data() + 24, 8);
    const auto expected_checksum = load_le(header.data() + 32, 8);
    const auto count = checked_count(rows, cols);
    const auto expected_size = header_size + 8 * static_cast<std::uint64_t>(count);

    // Validate length before allocating memory from untrusted dimensions.
    input.seekg(0, std::ios::end);
    const auto end = input.tellg();
    if (end == std::streampos(-1) ||
        static_cast<std::uint64_t>(static_cast<std::streamoff>(end)) != expected_size) {
        throw std::runtime_error(path + ": file length does not match dimensions");
    }
    input.seekg(static_cast<std::streamoff>(header_size), std::ios::beg);
    Matrix matrix(static_cast<std::size_t>(rows), static_cast<std::size_t>(cols), Uninitialized{});
    std::array<unsigned char, buffer_bytes> buffer{};
    std::uint64_t checksum = 0;
    for (std::size_t offset = 0; offset < count;) {
        const auto batch = std::min(count - offset, buffer.size() / 8);
        if (!input.read(reinterpret_cast<char*>(buffer.data()),
                        static_cast<std::streamsize>(batch * 8))) {
            throw std::runtime_error(path + ": cannot read complete payload");
        }
        for (std::size_t i = 0; i < batch; ++i) {
            const auto bits = load_le(buffer.data() + 8 * i, 8);
            checksum ^= bits;
            std::memcpy(&matrix.data[offset + i], &bits, sizeof(bits));
        }
        offset += batch;
    }
    if (checksum != expected_checksum) {
        throw std::runtime_error(path + ": checksum mismatch");
    }
    if (!std::all_of(matrix.data.begin(), matrix.data.end(),
                     [](double value) { return std::isfinite(value); })) {
        throw std::runtime_error(path + ": nonfinite matrix input");
    }
    return matrix;
}

void write_matrix(const std::string& path, const Matrix& matrix) {
    const auto count = checked_count(matrix.rows, matrix.cols);
    if (matrix.data.size() != count) {
        throw std::runtime_error("matrix dimensions do not match its storage");
    }
    std::array<unsigned char, header_size> header{};
    std::memcpy(header.data(), "DSAA3032", 8);
    store_le(header.data() + 8, 1, 4);
    store_le(header.data() + 12, 1, 4);
    store_le(header.data() + 16, matrix.rows, 8);
    store_le(header.data() + 24, matrix.cols, 8);
    store_le(header.data() + 32, matrix_checksum(matrix), 8);

    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error(path + ": cannot open output file");
    }
    output.write(reinterpret_cast<const char*>(header.data()), header.size());
    std::array<unsigned char, buffer_bytes> buffer{};
    for (std::size_t offset = 0; offset < count;) {
        const auto batch = std::min(count - offset, buffer.size() / 8);
        for (std::size_t i = 0; i < batch; ++i) {
            store_le(buffer.data() + 8 * i, double_bits(matrix.data[offset + i]), 8);
        }
        if (!output.write(reinterpret_cast<const char*>(buffer.data()),
                          static_cast<std::streamsize>(batch * 8))) {
            throw std::runtime_error(path + ": cannot write complete payload");
        }
        offset += batch;
    }
    output.close();
    if (!output) {
        throw std::runtime_error(path + ": cannot finish writing matrix");
    }
}

}  // namespace chain
