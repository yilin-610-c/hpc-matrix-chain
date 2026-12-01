#include "mpi_io.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>

namespace {

using HeaderBytes = std::array<unsigned char, 40>;
static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559,
              "MPI-IO requires IEEE-754 binary64");

MPI_Offset file_size(int rows, int cols) {
    return static_cast<MPI_Offset>(40) + static_cast<MPI_Offset>(rows) * cols * 8;
}

// All methods that can throw agree on failure before unwinding the collective handle.
class MatrixFile {
public:
    MPI_Comm comm;
    MPI_File handle = MPI_FILE_NULL;
    const std::string& path;

    MatrixFile(const std::string& filename, int mode, MPI_Comm comm)
        : comm(comm), path(filename) {
        const double one = 1.0;
        const unsigned char little_endian_one[] = {0, 0, 0, 0, 0, 0, 0xf0, 0x3f};
        const std::uint32_t integer_one = 1;
        require(std::memcmp(&one, little_endian_one, 8) == 0 &&
                *reinterpret_cast<const unsigned char*>(&integer_one) == 1,
                "native MPI-IO requires little-endian numbers");
        require(MPI_File_open(comm, path.c_str(), mode, MPI_INFO_NULL, &handle) == MPI_SUCCESS,
                "cannot open MPI file");
    }

    MatrixFile(const MatrixFile&) = delete;
    MatrixFile& operator=(const MatrixFile&) = delete;

    void require(bool local_ok, const char* reason) const {
        // All ranks agree before any throws: MPI_File_close is collective, so
        // one rank must not unwind this handle while peers enter another call.
        if (!checkpoint_ready(local_ok, comm)) throw std::runtime_error(path + ": " + reason);
    }

    void close() {
        const int rc = MPI_File_close(&handle);
        handle = MPI_FILE_NULL;
        require(rc == MPI_SUCCESS, "cannot close MPI file");
    }

    ~MatrixFile() {
        if (handle != MPI_FILE_NULL) MPI_File_close(&handle);
    }
};

template<class T>
T field(const HeaderBytes& bytes, std::size_t offset) {
    T value;
    std::memcpy(&value, bytes.data() + offset, sizeof(value));
    return value;
}

template<class T>
void store(HeaderBytes& bytes, std::size_t offset, T value) {
    std::memcpy(bytes.data() + offset, &value, sizeof(value));
}

bool transferred(int rc, const MPI_Status& status, MPI_Datatype type, int expected) {
    int actual = 0;
    return rc == MPI_SUCCESS && MPI_Get_count(&status, type, &actual) == MPI_SUCCESS &&
           actual == expected;
}

MatrixHeader read_header(const MatrixFile& file) {
    HeaderBytes bytes{};
    MPI_Status status;
    const int rc = MPI_File_read_at(file.handle, 0, bytes.data(), bytes.size(), MPI_BYTE, &status);
    file.require(transferred(rc, status, MPI_BYTE, bytes.size()), "cannot read complete 40-byte header");
    HeaderBytes root = bytes;
    MPI_Bcast(root.data(), root.size(), MPI_BYTE, 0, file.comm);
    file.require(bytes == root, "ranks read different headers");
    file.require(std::memcmp(bytes.data(), "DSAA3032", 8) == 0 &&
                 field<std::uint32_t>(bytes, 8) == 1 && field<std::uint32_t>(bytes, 12) == 1,
                 "invalid DSAA3032 magic, version or column-major flag");
    const auto rows = field<std::uint64_t>(bytes, 16);
    const auto cols = field<std::uint64_t>(bytes, 24);
    file.require(fits_mpi_matrix(rows, cols), "invalid dimensions or MPI count/offset limit exceeded");
    const MatrixHeader header{static_cast<int>(rows), static_cast<int>(cols), field<std::uint64_t>(bytes, 32)};
    MPI_Offset length;
    file.require(MPI_File_get_size(file.handle, &length) == MPI_SUCCESS &&
                 length == file_size(header.rows, header.cols), "file length does not match dimensions");
    return header;
}

void set_row_view(const MatrixFile& file, const Partition& part, int cols) {
    /* A row block is scattered in a column-major file. For [[1,2,3],[4,5,6]],
     * the payload is [1,4,2,5,3,6]; row 0 occupies payload byte offsets 0,16,32.
     * A Fortran-order subarray describes these segments without changing the
     * file layout. Reading consecutive MPI_DOUBLEs through this view packs
     * each column's local rows into a contiguous column-major buffer (ld=m_r).
     * A C-order subarray would describe the wrong elements. */
    MPI_Datatype derived = MPI_DATATYPE_NULL;
    bool ready = true;
    if (part.m_local > 0) {
        const int sizes[] = {part.m_global, cols};
        const int subsizes[] = {part.m_local, cols};
        const int starts[] = {part.row_offset, 0};
        ready = MPI_Type_create_subarray(2, sizes, subsizes, starts, MPI_ORDER_FORTRAN,
                                         MPI_DOUBLE, &derived) == MPI_SUCCESS &&
                MPI_Type_commit(&derived) == MPI_SUCCESS;
    }

    // Datatype creation is local; view installation is collective. Agree after
    // local preparation so every rank either installs its view or skips it.
    const bool all_ready = checkpoint_ready(ready, file.comm);
    // A zero-row rank has a valid basic view and transfers zero elements.
    // Subarrays require positive subsizes, so empty ranks do not create one.
    const MPI_Datatype type = part.m_local ? derived : MPI_DOUBLE;
    // The displacement 40 is in bytes and skips the header; the etype is one
    // double. Subsequent reads/writes follow only elements exposed by the view.
    // "native" is safe here because MatrixFile checks the little-endian format.
    const bool installed = all_ready &&
        MPI_File_set_view(file.handle, 40, MPI_DOUBLE, type, "native", MPI_INFO_NULL) == MPI_SUCCESS;
    if (derived != MPI_DATATYPE_NULL) MPI_Type_free(&derived);
    file.require(installed, "cannot create or set the MPI row view");
}

std::uint64_t global_checksum(const std::vector<double>& data, MPI_Comm comm) {
    // XOR is associative/commutative: disjoint local pieces can be reduced in
    // any rank order to reproduce the file checksum. memcpy preserves the bits
    // of each double (a numeric conversion would not). Empty ranks contribute 0.
    // This detects some corruption, but not element permutations or cancelling
    // changes; it must not replace element-wise layout/correctness tests.
    std::uint64_t local = 0, global = 0;
    for (const double& value : data) {
        std::uint64_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        local ^= bits;
    }
    MPI_Allreduce(&local, &global, 1, MPI_UINT64_T, MPI_BXOR, comm);
    return global;
}

}  // namespace

bool fits_mpi_matrix(std::uint64_t rows, std::uint64_t cols) {
    if (rows == 0 || cols == 0 || rows > std::numeric_limits<int>::max() / cols) return false;
    const auto count = rows * cols;
    return count <= std::numeric_limits<std::size_t>::max() / 8 &&
           count <= std::numeric_limits<MPI_Aint>::max() / 8 &&
           count <= (std::numeric_limits<MPI_Offset>::max() - 40) / 8;
}

bool checkpoint_ready(bool local_ok, MPI_Comm comm) {
    // Even successful ranks must call this at the same agreed point. MPI_LAND
    // returns false everywhere if any preparation failed, before peers enter a
    // dependent collective. Use int storage because the MPI datatype is MPI_INT.
    // This coordinates reported errors, not recovery from a crashed MPI rank.
    int local = local_ok, global;
    MPI_Allreduce(&local, &global, 1, MPI_INT, MPI_LAND, comm);
    return global != 0;
}

void check_local_error(char (&message)[512], MPI_Comm comm) {
    // prepare_collectively catches local exceptions before coming here. Elect
    // the first failing rank, then share its message and throw on every rank;
    // a failing rank alone must never jump into an extra error collective.
    int rank;
    MPI_Comm_rank(comm, &rank);
    const int no_error = std::numeric_limits<int>::max();
    const int candidate = message[0] ? rank : no_error;
    int first;
    MPI_Allreduce(&candidate, &first, 1, MPI_INT, MPI_MIN, comm);
    if (first != no_error) {
        MPI_Bcast(message, sizeof(message), MPI_CHAR, first, comm);
        throw std::runtime_error(message);
    }
}

MatrixHeader read_matrix_header(const std::string& filename) {
    MatrixFile file(filename, MPI_MODE_RDONLY, MPI_COMM_WORLD);
    const auto header = read_header(file);
    file.close();
    return header;
}

std::vector<double> read_distributed_matrix(const std::string& filename, const Partition& part,
                                            int cols, bool collective, std::uint64_t* out_checksum,
                                            Timer* timer, const std::string& phase) {
    if (timer) timer->start("open_header");
    MatrixFile file(filename, MPI_MODE_RDONLY, MPI_COMM_WORLD);
    const auto header = read_header(file);
    file.require(header.rows == part.m_global && header.cols == cols, "unexpected matrix dimensions");
    if (timer) timer->stop("open_header");
    const int count = part.m_local * cols;
    std::vector<double> data;
    if (timer) timer->start("allocation");
    prepare_collectively(file.comm, [&] { data.resize(count); });
    if (timer) timer->stop("allocation");
    if (timer) timer->start(phase);
    set_row_view(file, part, cols);
    double dummy = 0;
    double* buffer = count ? data.data() : &dummy;
    MPI_Status status;
    // Both modes use the same row view. read_all lets MPI coordinate payload
    // access across ranks; read is independent. Open/view/close and our error
    // checkpoints remain collective even in independent mode. Empty ranks call
    // read_all too, using a valid dummy address and a count of zero.
    const int rc = collective ? MPI_File_read_all(file.handle, buffer, count, MPI_DOUBLE, &status)
                              : MPI_File_read(file.handle, buffer, count, MPI_DOUBLE, &status);
    if (timer) timer->stop(phase);
    file.require(transferred(rc, status, MPI_DOUBLE, count), "incomplete MPI row read");
    if (timer) timer->start("checksum");
    file.require(std::all_of(data.begin(), data.end(), [](double x) { return std::isfinite(x); }),
                 "nonfinite matrix input");
    if (timer) timer->stop("checksum");
    if (timer) timer->start("open_header");
    file.close();
    if (timer) timer->stop("open_header");
    if (out_checksum) *out_checksum = header.checksum;
    return data;
}

bool verify_distributed_checksum(const std::vector<double>& local_data, std::uint64_t expected_checksum) {
    return global_checksum(local_data, MPI_COMM_WORLD) == expected_checksum;
}

chain::Matrix read_replicated_matrix(const std::string& filename, Timer* timer,
                                     const std::string& io_phase, const std::string& comm_phase) {
    if (timer) timer->start("open_header");
    // G1 avoids repeated payload reads: all ranks allocate the full operand,
    // rank 0 reads/checks it, then Bcast distributes the values. Headers are
    // still read by every rank. Do not XOR-reduce replicated payloads: duplicate
    // copies would cancel in pairs instead of checking each file element once.
    MatrixFile file(filename, MPI_MODE_RDONLY, MPI_COMM_WORLD);
    const auto header = read_header(file);
    if (timer) timer->stop("open_header");
    std::optional<chain::Matrix> matrix;
    if (timer) timer->start("allocation");
    prepare_collectively(file.comm, [&] { matrix.emplace(header.rows, header.cols, chain::Uninitialized{}); });
    if (timer) timer->stop("allocation");
    const int count = header.rows * header.cols;
    int rank;
    MPI_Comm_rank(file.comm, &rank);
    bool complete = true, valid_checksum = true, finite = true;
    if (rank == 0) {
        MPI_Status status;
        // No custom view was installed, so read_at's offset 40 uses the default
        // byte etype. The buffer datatype MPI_DOUBLE describes the payload.
        if (timer) timer->start(io_phase);
        const int rc = MPI_File_read_at(file.handle, 40, matrix->data.data(), count, MPI_DOUBLE, &status);
        if (timer) timer->stop(io_phase);
        complete = transferred(rc, status, MPI_DOUBLE, count);
        if (complete) {
            if (timer) timer->start("checksum");
            valid_checksum = chain::matrix_checksum(*matrix) == header.checksum;
            finite = std::all_of(matrix->data.begin(), matrix->data.end(), [](double x) { return std::isfinite(x); });
            if (timer) timer->stop("checksum");
        }
    }
    file.require(complete, "incomplete replicated matrix read");
    file.require(valid_checksum, "checksum mismatch");
    file.require(finite, "nonfinite matrix input");
    if (timer) timer->start("open_header");
    file.close();
    if (timer) timer->stop("open_header");
    // All preparation/checks succeeded together before any rank broadcasts.
    if (timer) timer->start(comm_phase);
    const int rc = MPI_Bcast(matrix->data.data(), count, MPI_DOUBLE, 0, file.comm);
    if (timer) timer->stop(comm_phase);
    file.require(rc == MPI_SUCCESS, "replicated broadcast failed");
    return std::move(*matrix);
}

chain::Matrix read_replicated_matrix_parallel(const std::string& filename, const Partition& part,
                                              Timer* timer, const std::string& io_phase,
                                              const std::string& comm_phase) {
    if (timer) timer->start("open_header");
    MatrixFile file(filename, MPI_MODE_RDONLY, MPI_COMM_WORLD);
    const auto header = read_header(file);
    int rank, size;
    MPI_Comm_rank(file.comm, &rank);
    MPI_Comm_size(file.comm, &size);
    file.require(part.rank == rank && part.size == size && part.m_global == header.cols &&
                 part.m_local == Partition::get_local_rows(rank, size, header.cols) &&
                 part.row_offset == Partition::get_row_offset(rank, size, header.cols),
                 "invalid replicated column partition");
    if (timer) timer->stop("open_header");
    std::optional<chain::Matrix> matrix;
    std::vector<double> local;
    std::vector<int> counts, offsets;
    if (timer) timer->start("allocation");
    prepare_collectively(file.comm, [&] {
        matrix.emplace(header.rows, header.cols, chain::Uninitialized{});
        local.resize(header.rows * part.m_local);
        counts.resize(size);
        offsets.resize(size);
        for (int r = 0; r < size; ++r) {
            counts[r] = header.rows * Partition::get_local_rows(r, size, header.cols);
            offsets[r] = header.rows * Partition::get_row_offset(r, size, header.cols);
        }
    });
    if (timer) timer->stop("allocation");
    if (timer) timer->start(io_phase);
    // Whole columns are contiguous. The basic view starts at this slice's byte offset.
    const MPI_Offset offset = 40 + static_cast<MPI_Offset>(part.row_offset) * header.rows * 8;
    file.require(MPI_File_set_view(file.handle, offset, MPI_DOUBLE, MPI_DOUBLE,
                                   "native", MPI_INFO_NULL) == MPI_SUCCESS, "cannot set column view");
    MPI_Status status;
    double dummy = 0;
    const int count = static_cast<int>(local.size());
    const int rc = MPI_File_read_all(file.handle, count ? local.data() : &dummy, count, MPI_DOUBLE, &status);
    if (timer) timer->stop(io_phase);
    file.require(transferred(rc, status, MPI_DOUBLE, count), "incomplete column slice read");
    if (timer) timer->start("checksum");
    file.require(std::all_of(local.begin(), local.end(), [](double x) { return std::isfinite(x); }),
                 "nonfinite matrix input");
    file.require(global_checksum(local, file.comm) == header.checksum, "checksum mismatch");
    if (timer) timer->stop("checksum");
    if (timer) timer->start("open_header");
    file.close();
    if (timer) timer->stop("open_header");
    if (timer) timer->start(comm_phase);
    const int gathered = MPI_Allgatherv(count ? local.data() : &dummy, count, MPI_DOUBLE,
                                       matrix->data.data(), counts.data(), offsets.data(), MPI_DOUBLE, file.comm);
    if (timer) timer->stop(comm_phase);
    file.require(gathered == MPI_SUCCESS, "replicated Allgatherv failed");
    return std::move(*matrix);
}

void write_distributed_matrix(const std::string& filename, const std::vector<double>& local_data,
                              const Partition& part, int cols, MPI_Comm comm) {
    // Disjoint D_r blocks provide the global checksum without gathering D.
    // Rank 0 writes the header once; row views then place each rank's payload
    // into its final columns. Output is always collective, regardless of --io.
    const bool valid = cols > 0 && fits_mpi_matrix(part.m_global, cols) &&
                       local_data.size() == static_cast<std::size_t>(part.m_local) * cols;
    if (!checkpoint_ready(valid, comm)) throw std::runtime_error("invalid distributed output dimensions");
    const auto checksum = global_checksum(local_data, comm);
    MatrixFile file(filename, MPI_MODE_CREATE | MPI_MODE_WRONLY, comm);
    // CREATE alone need not truncate an existing file; set its exact length so
    // overwriting a larger previous D cannot leave a stale payload suffix.
    file.require(MPI_File_set_size(file.handle, file_size(part.m_global, cols)) == MPI_SUCCESS,
                 "cannot size output file");
    MPI_Status status;
    bool wrote_header = true;
    if (part.rank == 0) {
        HeaderBytes bytes{};
        std::memcpy(bytes.data(), "DSAA3032", 8);
        store(bytes, 8, std::uint32_t{1});
        store(bytes, 12, std::uint32_t{1});
        store(bytes, 16, static_cast<std::uint64_t>(part.m_global));
        store(bytes, 24, static_cast<std::uint64_t>(cols));
        store(bytes, 32, checksum);
        const int rc = MPI_File_write_at(file.handle, 0, bytes.data(), bytes.size(), MPI_BYTE, &status);
        wrote_header = transferred(rc, status, MPI_BYTE, bytes.size());
    }
    file.require(wrote_header, "cannot write complete header");
    set_row_view(file, part, cols);
    const int count = static_cast<int>(local_data.size());
    double dummy = 0;
    const int rc = MPI_File_write_all(file.handle, count ? local_data.data() : &dummy, count, MPI_DOUBLE, &status);
    file.require(transferred(rc, status, MPI_DOUBLE, count), "incomplete MPI row write");
    file.close();
}
