#include "shm.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
void require_all(bool ok, MPI_Comm comm, const char* message) {
    if (!checkpoint_ready(ok, comm)) throw std::runtime_error(message);
}

struct LocalFile {
    MPI_File handle = MPI_FILE_NULL;
    ~LocalFile() { if (handle != MPI_FILE_NULL) MPI_File_close(&handle); }
};
struct Types {
    std::vector<MPI_Datatype> values;
    ~Types() { for (auto& type : values) if (type != MPI_DATATYPE_NULL) MPI_Type_free(&type); }
};
}

SharedWindow::~SharedWindow() { release(); }

void SharedWindow::release() {
    if (win_ != MPI_WIN_NULL) {
        if (locked_) MPI_Win_unlock_all(win_);
        MPI_Win_free(&win_);
    }
    locked_ = false;
    base_ = nullptr;
    elements_ = 0;
}

void SharedWindow::allocate(std::size_t elements, MPI_Comm node, MPI_Comm world) {
    node_ = node;
    world_ = world;
    require_all(win_ == MPI_WIN_NULL && elements > 0 &&
                elements <= static_cast<std::size_t>(std::numeric_limits<MPI_Aint>::max()) / sizeof(double),
                world_, "invalid shared allocation size");
    int node_rank;
    MPI_Comm_rank(node_, &node_rank);
    void* local = nullptr;
    const MPI_Aint bytes = static_cast<MPI_Aint>(elements * sizeof(double));
    const int rc = MPI_Win_allocate_shared(node_rank == 0 ? bytes : 0, sizeof(double), MPI_INFO_NULL,
                                           node_, &local, &win_);
    require_all(rc == MPI_SUCCESS, world_, "shared allocation failed");
    MPI_Aint actual = 0;
    int unit = 0;
    const int queried = MPI_Win_shared_query(win_, 0, &actual, &unit, &base_);
    int* model = nullptr, found = 0;
    const int attr = MPI_Win_get_attr(win_, MPI_WIN_MODEL, &model, &found);
    require_all(queried == MPI_SUCCESS && actual == bytes && unit == sizeof(double) && base_ &&
                attr == MPI_SUCCESS && found && *model == MPI_WIN_UNIFIED,
                world_, "shared window requires a unified memory model and valid mapping");
    locked_ = MPI_Win_lock_all(0, win_) == MPI_SUCCESS;
    require_all(locked_, world_, "cannot open shared window access epoch");
    elements_ = elements;
}

void SharedWindow::sync() {
    // Publish stores before signaling readers, then refresh each reader's view.
    const int before = MPI_Win_sync(win_);
    const int barrier = MPI_Barrier(node_);
    const int after = MPI_Win_sync(win_);
    require_all(before == MPI_SUCCESS && barrier == MPI_SUCCESS && after == MPI_SUCCESS,
                world_, "shared window publication failed");
}

SharedOperandStore::SharedOperandStore(MPI_Comm world, int virtual_nodes) : world_(world) {
    try {
    MPI_Comm_rank(world_, &rank_);
    MPI_Comm_size(world_, &size_);
    require_all(virtual_nodes > 0, world_, "invalid virtual node count");
    MPI_Comm physical = MPI_COMM_NULL;
    require_all(MPI_Comm_split_type(world_, MPI_COMM_TYPE_SHARED, rank_, MPI_INFO_NULL, &physical) == MPI_SUCCESS,
                world_, "cannot create shared-memory communicator");
    const int rc = MPI_Comm_split(physical, rank_ % virtual_nodes, rank_, &node_);
    MPI_Comm_free(&physical);
    require_all(rc == MPI_SUCCESS, world_, "cannot create shared-memory test groups");
    MPI_Comm_rank(node_, &node_rank_);
    require_all(MPI_Comm_split(world_, node_rank_ == 0 ? 0 : MPI_UNDEFINED, rank_, &leaders_) == MPI_SUCCESS,
                world_, "cannot create node-leader communicator");
    int owner = rank_;
    MPI_Bcast(&owner, 1, MPI_INT, 0, node_);
    prepare_collectively(world_, [&] { owners_.resize(size_); leaders_world_.reserve(size_); });
    MPI_Allgather(&owner, 1, MPI_INT, owners_.data(), 1, MPI_INT, world_);
    for (int r = 0; r < size_; ++r) if (owners_[r] == r) leaders_world_.push_back(r);
    } catch (...) {
        if (leaders_ != MPI_COMM_NULL) MPI_Comm_free(&leaders_);
        if (node_ != MPI_COMM_NULL) MPI_Comm_free(&node_);
        throw;
    }
}

SharedOperandStore::~SharedOperandStore() {
    t_.release();
    c_.release();
    b_.release();
    if (leaders_ != MPI_COMM_NULL) MPI_Comm_free(&leaders_);
    if (node_ != MPI_COMM_NULL) MPI_Comm_free(&node_);
}

void SharedOperandStore::allocate(SharedWindow& window, int rows, int cols) {
    require_all(rows > 0 && cols > 0 && fits_mpi_matrix(rows, cols), world_, "shared matrix exceeds count/offset limits");
    window.allocate(static_cast<std::size_t>(rows) * cols, node_, world_);
}
void SharedOperandStore::allocate_B(int k, int n) { allocate(b_, k, n); }
void SharedOperandStore::allocate_C(int n, int p) { allocate(c_, n, p); }
void SharedOperandStore::allocate_T(int k, int p) { allocate(t_, k, p); }

void SharedOperandStore::read_operand(SharedWindow& window, const std::string& path, int rows, int cols,
                                       Timer& timer, const std::string& io_phase, const std::string& comm_phase) {
    timer.start("open_header");
    const auto header = read_matrix_header(path);
    require_all(header.rows == rows && header.cols == cols, world_, "shared operand dimensions changed during run");
    timer.stop("open_header");
    // Only leaders perform local file operations; all world ranks reach the error checkpoint.
    prepare_collectively(world_, [&] {
        if (node_rank_ != 0) return;
        timer.start(io_phase);
        LocalFile file;
        if (MPI_File_open(MPI_COMM_SELF, path.c_str(), MPI_MODE_RDONLY, MPI_INFO_NULL, &file.handle) != MPI_SUCCESS)
            throw std::runtime_error(path + ": cannot open shared operand file");
        MPI_Offset length = 0;
        if (MPI_File_get_size(file.handle, &length) != MPI_SUCCESS || length != 40 + static_cast<MPI_Offset>(rows) * cols * 8)
            throw std::runtime_error(path + ": shared operand length mismatch");
        MPI_Status status;
        int got = 0;
        if (MPI_File_read_at(file.handle, 40, window.data(), rows * cols, MPI_DOUBLE, &status) != MPI_SUCCESS ||
            MPI_Get_count(&status, MPI_DOUBLE, &got) != MPI_SUCCESS || got != rows * cols)
            throw std::runtime_error(path + ": incomplete shared operand read");
        if (MPI_File_close(&file.handle) != MPI_SUCCESS) throw std::runtime_error(path + ": cannot close shared operand");
        timer.stop(io_phase);
        timer.start("checksum");
        std::uint64_t checksum = 0;
        for (int i = 0; i < rows * cols; ++i) {
            if (!std::isfinite(window.data()[i])) throw std::runtime_error(path + ": nonfinite matrix input");
            std::uint64_t bits;
            std::memcpy(&bits, window.data() + i, sizeof(bits));
            checksum ^= bits;
        }
        if (checksum != header.checksum) throw std::runtime_error(path + ": checksum mismatch");
        timer.stop("checksum");
    });
    timer.start(comm_phase);
    window.sync();
    timer.stop(comm_phase);
}
void SharedOperandStore::read_B(const std::string& path, int k, int n, Timer& timer) {
    read_operand(b_, path, k, n, timer, "io_B", "comm_B");
}
void SharedOperandStore::read_C(const std::string& path, int n, int p, Timer& timer) {
    read_operand(c_, path, n, p, timer, "io_C", "comm_C");
}

void SharedOperandStore::publish_T_copy(const std::vector<double>& local, const Partition& part, int p, Timer& timer) {
    prepare_collectively(world_, [&] {
        if (local.size() != static_cast<std::size_t>(part.m_local) * p)
            throw std::invalid_argument("invalid local shared T size");
        if (!part.m_local) return;
        timer.start("t_repack");
        for (int col = 0; col < p; ++col)
            std::copy_n(local.data() + col * part.m_local, part.m_local,
                        t_.data() + part.row_offset + col * part.m_global);
        timer.stop("t_repack");
    });
    publish_T_direct(part, p, timer);
}

void SharedOperandStore::publish_T_direct(const Partition& part, int p, Timer& timer) {
    t_.sync();
    Types types;
    prepare_collectively(world_, [&] {
        if (node_rank_ != 0 || leaders_world_.size() == 1) return;
        types.values.resize(size_, MPI_DATATYPE_NULL);
        for (int r = 0; r < size_; ++r) {
            const int rows = Partition::get_local_rows(r, size_, part.m_global);
            if (!rows) continue;
            if (MPI_Type_vector(p, rows, part.m_global, MPI_DOUBLE, &types.values[r]) != MPI_SUCCESS ||
                MPI_Type_commit(&types.values[r]) != MPI_SUCCESS)
                throw std::runtime_error("cannot create shared T row-block datatype");
        }
    });
    bool ok = true;
    timer.start("t_comm");
    if (node_rank_ == 0 && leaders_world_.size() > 1) {
        // Owners are gathered explicitly; world ranks need not be grouped by node.
        for (int r = 0; r < size_; ++r) {
            if (types.values[r] == MPI_DATATYPE_NULL) continue;
            const int root = static_cast<int>(std::lower_bound(leaders_world_.begin(), leaders_world_.end(), owners_[r]) - leaders_world_.begin());
            const int offset = Partition::get_row_offset(r, size_, part.m_global);
            if (MPI_Bcast(t_.data() + offset, 1, types.values[r], root, leaders_) != MPI_SUCCESS) ok = false;
        }
    }
    timer.stop("t_comm");
    require_all(ok, world_, "inter-node shared T exchange failed");
    t_.sync();
}

void SharedOperandStore::print_memory_summary() const {
    if (rank_ == 0)
        std::cout << "SHARED_MEMORY groups=" << leaders_world_.size() << " B_bytes_per_group=" << b_.bytes()
                  << " C_bytes_per_group=" << c_.bytes() << " T_bytes_per_group=" << t_.bytes()
                  << " total_bytes_per_group=" << b_.bytes() + c_.bytes() + t_.bytes() << '\n';
}

void report_process_memory(MPI_Comm world) {
    MPI_Comm node;
    MPI_Comm_split_type(world, MPI_COMM_TYPE_SHARED, 0, MPI_INFO_NULL, &node);
    int rank, node_rank;
    MPI_Comm_rank(world, &rank);
    MPI_Comm_rank(node, &node_rank);
    MPI_Barrier(world);
    long long pss = 0;
    bool found = false;
    try {
        for (const char* path : {"/proc/self/smaps_rollup", "/proc/self/smaps"}) {
            std::ifstream input(path);
            std::string line;
            while (std::getline(input, line)) {
                long long value;
                if (std::sscanf(line.c_str(), "Pss: %lld kB", &value) == 1) { pss += value; found = true; }
            }
            if (found) break;
        }
    } catch (const std::exception&) { found = false; }
    const bool available = checkpoint_ready(found, world);
    long long node_sum = 0, sum = 0, lo = 0, hi = 0;
    MPI_Reduce(&pss, &node_sum, 1, MPI_LONG_LONG_INT, MPI_SUM, 0, node);
    long long contribution = node_rank == 0 ? node_sum : 0;
    MPI_Reduce(&contribution, &sum, 1, MPI_LONG_LONG_INT, MPI_SUM, 0, world);
    MPI_Reduce(&contribution, &hi, 1, MPI_LONG_LONG_INT, MPI_MAX, 0, world);
    if (node_rank != 0) contribution = std::numeric_limits<long long>::max();
    MPI_Reduce(&contribution, &lo, 1, MPI_LONG_LONG_INT, MPI_MIN, 0, world);
    int leader = node_rank == 0, nodes = 0;
    MPI_Reduce(&leader, &nodes, 1, MPI_INT, MPI_SUM, 0, world);
    if (rank == 0) {
        if (available)
            std::cout << "PSS snapshot=after_output nodes=" << nodes << " total_kib=" << sum
                      << " node_min_kib=" << lo << " node_max_kib=" << hi << '\n';
        else std::cout << "PSS unavailable: cannot read all process Pss fields\n";
    }
    MPI_Comm_free(&node);
}
