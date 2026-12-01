#include "cli.hpp"
#include "gemm.hpp"
#include "matrix_io.hpp"
#include "mpi_io.hpp"
#include "t_exchange.hpp"
#include "timing.hpp"
#include "shm.hpp"

#include <mpi.h>

#include <exception>
#include <iostream>
#include <limits>
#include <new>
#include <optional>
#include <algorithm>
#include <stdexcept>
#include <string>

namespace {

struct GemmStats {
    int team = 0;
    std::size_t split = 0;
};

void local_gemm(const ProgramArgs& args, const double* x, const double* y, double* z,
                int m, int k, int n, int ldx, int ldy, int ldz, GemmStats& stats) {
    if (!m || !k || !n) return;
    if (args.impl == "hybrid") {
        const chain::ParallelConfig config{args.num_threads, chain::parse_schedule(args.schedule),
                                            chain::SplitMode::automatic};
        stats.team = chain::gemm_parallel_packed(x, y, z, m, k, n, ldx, ldy, ldz,
                                                 args.block_size, config, &stats.split);
    } else {
        chain::gemm_blocked_packed(x, y, z, m, k, n, ldx, ldy, ldz, args.block_size);
        stats.team = 1;
        stats.split = 1;
    }
}

void print_gemm_stats(const ProgramArgs& args, const GemmStats& first, const GemmStats& second, int rank) {
    unsigned long long local[4] = {static_cast<unsigned long long>(first.team), first.split,
                                   static_cast<unsigned long long>(second.team), second.split};
    unsigned long long lo[4], hi[4];
    MPI_Reduce(local, lo, 4, MPI_UNSIGNED_LONG_LONG, MPI_MIN, 0, MPI_COMM_WORLD);
    MPI_Reduce(local, hi, 4, MPI_UNSIGNED_LONG_LONG, MPI_MAX, 0, MPI_COMM_WORLD);
    if (rank == 0)
        std::cout << "GEMM impl=" << args.impl << " requested_threads=" << (args.impl == "hybrid" ? args.num_threads : 1)
                  << " schedule=" << args.schedule << " team1_min=" << lo[0] << " team1_max=" << hi[0]
                  << " split1_max=" << hi[1] << " team2_min=" << lo[2] << " team2_max=" << hi[2]
                  << " split2_max=" << hi[3] << '\n';
}

bool use_left_order(const std::string& order, std::size_t rows, std::size_t inner,
                    std::size_t columns, std::size_t output_columns) {
    if (order != "auto") return order == "left";
    // Compare arithmetic counts (omitting the common factor 2), not measured
    // runtime or communication cost. Strict < makes equal costs choose right.
    // Each triple contains a validated input element count (< 2^61) and one
    // dimension (< 2^61). Both sums fit exactly, even before allocating D.
    using Count = unsigned __int128;
    const Count m = rows, k = inner, n = columns, p = output_columns;
    return m * n * (k + p) < k * p * (m + n);
}

chain::Matrix multiply_packed(const chain::Matrix& x, const chain::Matrix& y, int block,
                              Timer& timer, const std::string& phase) {
    timer.start("allocation");
    chain::Matrix z(x.rows, y.cols, chain::Uninitialized{});
    timer.stop("allocation");
    timer.start(phase);
    chain::gemm_blocked_packed(x.data.data(), y.data.data(), z.data.data(),
                              x.rows, x.cols, y.cols, x.rows, y.rows, z.rows, block);
    timer.stop(phase);
    return z;
}

void run_serial_reference(const ProgramArgs& args) {
    Timer timer(MPI_COMM_WORLD);
    timer.start("e2e");
    timer.start("io_A");
    const auto a = chain::read_matrix(args.file_A);
    timer.stop("io_A");
    timer.start("io_B");
    const auto b = chain::read_matrix(args.file_B);
    timer.stop("io_B");
    timer.start("io_C");
    const auto c = chain::read_matrix(args.file_C);
    timer.stop("io_C");
    if (a.cols != b.rows) {
        throw std::invalid_argument("A.cols (" + std::to_string(a.cols) +
                                    ") must equal B.rows (" + std::to_string(b.rows) + ")");
    }
    if (b.cols != c.rows) {
        throw std::invalid_argument("B.cols (" + std::to_string(b.cols) +
                                    ") must equal C.rows (" + std::to_string(c.rows) + ")");
    }

    const bool left = use_left_order(args.order, a.rows, a.cols, b.cols, c.cols);
    std::cout << "A: " << a.rows << 'x' << a.cols << ", B: " << b.rows << 'x' << b.cols
              << ", C: " << c.rows << 'x' << c.cols << '\n'
              << "Selected order: " << (left ? "left" : "right")
              << " (requested " << args.order << ")\n";
    timer.start("compute");
    const auto t = left ? multiply_packed(a, b, args.block_size, timer, "gemm1")
                        : multiply_packed(b, c, args.block_size, timer, "gemm1");
    const auto d = left ? multiply_packed(t, c, args.block_size, timer, "gemm2")
                        : multiply_packed(a, t, args.block_size, timer, "gemm2");
    timer.stop("compute");
    timer.start("io_D");
    chain::write_matrix(args.file_D, d);
    timer.stop("io_D");
    timer.stop("e2e");
    double total = 0, accounted = 0;
    for (const auto& e : timer.events()) {
        if (e.name == "e2e") total = e.time;
        else if (e.name != "compute" && e.name != "t_exchange" && e.name != "other") accounted += e.time;
    }
    timer.add("other", std::max(0.0, total - accounted));
    report_process_memory(MPI_COMM_WORLD);
    timer.gather_and_print(0, 1);
    std::cout << "Output: D (" << d.rows << 'x' << d.cols << ") written to " << args.file_D << '\n';
}

void check_mpi_arguments(const ProgramArgs& args, int rank) {
    // MPMD launches can supply different valid argument lists to different ranks.
    std::string local, root;
    prepare_collectively(MPI_COMM_WORLD, [&] {
        local = args.impl + '\0' + args.io_mode + '\0' + args.order + '\0' + args.file_A + '\0' +
                args.file_B + '\0' + args.file_C + '\0' + args.file_D + '\0' +
                args.replicated_io + '\0' + args.t_exchange + '\0' + std::to_string(args.block_size) + '\0' +
                std::to_string(args.num_threads) + '\0' + args.schedule + '\0' +
                args.shm_t_write + '\0' + std::to_string(args.virtual_nodes);
        if (local.size() > static_cast<std::size_t>(std::numeric_limits<int>::max()))
            throw std::invalid_argument("MPI command line is too long");
        if (rank == 0) root = local;
    });
    int length = static_cast<int>(root.size());
    MPI_Bcast(&length, 1, MPI_INT, 0, MPI_COMM_WORLD);
    prepare_collectively(MPI_COMM_WORLD, [&] { root.resize(length); });
    MPI_Bcast(root.data(), length, MPI_CHAR, 0, MPI_COMM_WORLD);
    if (!checkpoint_ready(root == local, MPI_COMM_WORLD))
        throw std::invalid_argument("MPI ranks must agree on implementation, order, I/O mode and file paths");
}

void run_mpi_distributed(const ProgramArgs& args, int rank, int size) {
    check_mpi_arguments(args, rank);
    Timer timer(MPI_COMM_WORLD);
    MPI_Barrier(MPI_COMM_WORLD);
    timer.start("e2e");
    timer.start("open_header");
    const auto a = read_matrix_header(args.file_A);
    const auto b = read_matrix_header(args.file_B);
    const auto c = read_matrix_header(args.file_C);
    timer.stop("open_header");
    const int m = a.rows, k = a.cols, n = b.cols, p = c.cols;
    const bool left = use_left_order(args.order, m, k, n, p);
    prepare_collectively(MPI_COMM_WORLD, [&] {
        if (k != b.rows || n != c.rows)
            throw std::invalid_argument("incompatible chain dimensions: A.cols must equal B.rows and B.cols must equal C.rows");
        if (!fits_mpi_matrix(m, p) || !(left ? fits_mpi_matrix(m, n) : fits_mpi_matrix(k, p)))
            throw std::invalid_argument("output or intermediate exceeds MPI count/offset limit");
    });

    const Partition part(rank, size, m), k_part(rank, size, k);
    std::uint64_t checksum;
    const auto local_a = read_distributed_matrix(args.file_A, part, k, args.io_mode == "collective",
                                                 &checksum, &timer, "io_A");
    timer.start("checksum");
    const bool a_valid = verify_distributed_checksum(local_a, checksum);
    timer.stop("checksum");
    if (!a_valid) throw std::runtime_error(args.file_A + ": checksum mismatch");

    std::optional<SharedOperandStore> shared;
    if (args.impl == "shm") {
        timer.start("allocation");
        shared.emplace(MPI_COMM_WORLD, args.virtual_nodes);
        if (left) shared->allocate_B(k, n);
        shared->allocate_C(n, p);
        if (!left) shared->allocate_T(k, p);
        timer.stop("allocation");
    }
    std::optional<chain::Matrix> full_b, full_c;
    std::vector<double> local_b;
    if (left && shared) {
        shared->read_B(args.file_B, k, n, timer);
    } else if (left) {
        full_b = args.replicated_io == "root"
            ? read_replicated_matrix(args.file_B, &timer, "io_B", "comm_B")
            : read_replicated_matrix_parallel(args.file_B, Partition(rank, size, n), &timer, "io_B", "comm_B");
    } else {
        local_b = read_distributed_matrix(args.file_B, k_part, n, args.io_mode == "collective",
                                          &checksum, &timer, "io_B");
        timer.start("checksum");
        const bool b_valid = verify_distributed_checksum(local_b, checksum);
        timer.stop("checksum");
        if (!b_valid) throw std::runtime_error(args.file_B + ": checksum mismatch");
    }
    if (shared) shared->read_C(args.file_C, n, p, timer);
    else full_c = args.replicated_io == "root"
        ? read_replicated_matrix(args.file_C, &timer, "io_C", "comm_C")
        : read_replicated_matrix_parallel(args.file_C, Partition(rank, size, p), &timer, "io_C", "comm_C");
    const double* b_data = shared ? shared->B_ptr() : (full_b ? full_b->data.data() : nullptr);
    const double* c_data = shared ? shared->C_ptr() : full_c->data.data();

    std::vector<double> local_t, local_d;
    timer.start("allocation");
    prepare_collectively(MPI_COMM_WORLD, [&] {
        if (!shared && ((left && (full_b->rows != static_cast<std::size_t>(k) || full_b->cols != static_cast<std::size_t>(n))) ||
            full_c->rows != static_cast<std::size_t>(n) || full_c->cols != static_cast<std::size_t>(p)))
            throw std::runtime_error("replicated input dimensions changed during the run");
        local_d.resize(part.m_local * p);
        if (left || !shared || args.shm_t_write == "copy")
            local_t.resize(left ? part.m_local * n : k_part.m_local * p);
    });
    timer.stop("allocation");

    GemmStats first_stats, second_stats;
    timer.start("compute");
    prepare_collectively(MPI_COMM_WORLD, [&] {
        const int rows = left ? part.m_local : k_part.m_local;
        if (!rows) return;
        timer.start("gemm1");
        if (left)
            local_gemm(args, local_a.data(), b_data, local_t.data(),
                       rows, k, n, rows, k, rows, first_stats);
        else {
            const bool direct = shared && args.shm_t_write == "direct";
            local_gemm(args, local_b.data(), c_data, direct ? shared->T_ptr() + k_part.row_offset : local_t.data(),
                       rows, n, p, rows, n, direct ? k : rows, first_stats);
        }
        timer.stop("gemm1");
    });

    TExchangeResult exchanged;
    if (!left) {
        const double begin = MPI_Wtime();
        if (shared) {
            if (args.shm_t_write == "copy") shared->publish_T_copy(local_t, k_part, p, timer);
            else shared->publish_T_direct(k_part, p, timer);
        } else {
            exchanged = exchange_T_right_order(local_t, k_part, p,
                args.t_exchange == "x1" ? TExchangeMode::X1_REPACK : TExchangeMode::X2_DERIVED_TYPE, MPI_COMM_WORLD);
            timer.add("t_comm", exchanged.exchange_time);
            timer.add("t_repack", exchanged.repack_time);
        }
        const double elapsed = MPI_Wtime() - begin;
        double accounted_exchange = 0;
        for (const auto& event : timer.events())
            if (event.name == "t_comm" || event.name == "t_repack") accounted_exchange += event.time;
        timer.add("t_exchange", elapsed);
        timer.add("t_setup", std::max(0.0, elapsed - accounted_exchange));
    }
    prepare_collectively(MPI_COMM_WORLD, [&] {
        const int rows = part.m_local;
        if (!rows) return;
        timer.start("gemm2");
        if (left)
            local_gemm(args, local_t.data(), c_data, local_d.data(),
                       rows, n, p, rows, n, rows, second_stats);
        else
            local_gemm(args, local_a.data(), shared ? shared->T_ptr() : exchanged.T_global.data(), local_d.data(),
                       rows, k, p, rows, k, rows, second_stats);
        timer.stop("gemm2");
    });
    timer.stop("compute");
    timer.start("io_D");
    write_distributed_matrix(args.file_D, local_d, part, p, MPI_COMM_WORLD);
    timer.stop("io_D");
    timer.start("sync");
    MPI_Barrier(MPI_COMM_WORLD);
    timer.stop("sync");
    timer.stop("e2e");
    double total = 0, accounted = 0;
    for (const auto& e : timer.events()) {
        if (e.name == "e2e") total = e.time;
        else if (e.name != "compute" && e.name != "t_exchange" && e.name != "other") accounted += e.time;
    }
    timer.add("other", std::max(0.0, total - accounted));
    if (rank == 0) {
        std::cout << "Completed: A(" << m << 'x' << k << "), B(" << k << 'x' << n
                  << "), C(" << n << 'x' << p << "), D(" << m << 'x' << p << "), "
                  << size << " ranks, order=" << (left ? "left" : "right")
                  << ", io=" << args.io_mode << ", output=" << args.file_D << '\n'
                  << "CONFIG kernel=packed block=" << args.block_size << " impl=" << args.impl
                  << " replicated_io=" << (shared ? "node-root" : args.replicated_io)
                  << " t_exchange=" << (left ? "none" : (shared ? "leaders-bcast" : args.t_exchange)) << '\n'
                  << "T_MEMORY temp_buffer_bytes=" << exchanged.temp_buffer_bytes
                  << " global_buffer_bytes=" << exchanged.T_global.size() * sizeof(double) << '\n';
    }
    if (shared) {
        shared->print_memory_summary();
        if (rank == 0) std::cout << "SHM_T_WRITE strategy=" << args.shm_t_write
                                 << " local_temp_bytes_rank0=" << local_t.size() * sizeof(double) << '\n';
    }
    report_process_memory(MPI_COMM_WORLD);
    print_gemm_stats(args, first_stats, second_stats, rank);
    timer.gather_and_print(rank, size);
}

}  // namespace

int main(int argc, char** argv) {
    int provided = MPI_THREAD_SINGLE;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    int rank, world_size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);
    if (!checkpoint_ready(provided >= MPI_THREAD_FUNNELED, MPI_COMM_WORLD)) {
        if (rank == 0) std::cerr << "chain_mpi: MPI thread support insufficient\n";
        MPI_Finalize();
        return 1;
    }

    enum { run, help, invalid };
    int local[2] = {run, rank};
    ProgramArgs args;
    std::string error;
    try {
        args = parse_args(argc, argv);
        if (args.help) local[0] = help;
    } catch (const std::exception& e) {
        local[0] = invalid;
        error = e.what();
    }

    // MAXLOC selects the highest status and the first rank that reported it.
    int result[2];
    MPI_Allreduce(local, result, 1, MPI_2INT, MPI_MAXLOC, MPI_COMM_WORLD);
    int exit_code = 0;
    if (result[0] == invalid) {
        exit_code = 1;
        if (rank == result[1]) {
            std::cerr << "chain_mpi: " << error << ". See --help for usage.\n";
        }
    } else if (result[0] == help) {
        if (rank == 0) print_help();
    } else {
        try {
            // One rank uses the ordinary P1-format reader/writer as a reference;
            // multiple ranks exercise MPI file views and coordinated failures.
            // Hybrid and SHM use their implementation path even with a single rank.
            if (world_size == 1 && args.impl == "mpi") run_serial_reference(args);
            else run_mpi_distributed(args, rank, world_size);
        } catch (const std::bad_alloc&) {
            if (rank == 0) std::cerr << "chain_mpi: insufficient memory for matrix calculation\n";
            exit_code = 1;
        } catch (const std::exception& e) {
            if (rank == 0) std::cerr << "chain_mpi: " << e.what() << '\n';
            exit_code = 1;
        }
    }

    MPI_Finalize();
    return exit_code;
}
