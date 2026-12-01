#ifndef PROJECT2_MPI_IO_HPP
#define PROJECT2_MPI_IO_HPP

#include "matrix_io.hpp"
#include "partition.hpp"
#include "timing.hpp"

#include <mpi.h>

#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

struct MatrixHeader {
    int rows;
    int cols;
    std::uint64_t checksum;
};

bool fits_mpi_matrix(std::uint64_t rows, std::uint64_t cols);
bool checkpoint_ready(bool local_ok, MPI_Comm comm);
void check_local_error(char (&message)[512], MPI_Comm comm);

// The callback performs local work only. All ranks reach the same checkpoint.
template<class Function>
void prepare_collectively(MPI_Comm comm, Function local_work) {
    char error[512] = {};
    try {
        local_work();
    } catch (const std::exception& e) {
        std::snprintf(error, sizeof(error), "%s", e.what());
    }
    check_local_error(error, comm);
}

// All ranks in MPI_COMM_WORLD call the read helpers with the same path and mode.
MatrixHeader read_matrix_header(const std::string& filename);
std::vector<double> read_distributed_matrix(const std::string& filename, const Partition& part,
                                            int cols, bool collective, std::uint64_t* out_checksum,
                                            Timer* timer = nullptr, const std::string& phase = "io_A");
bool verify_distributed_checksum(const std::vector<double>& local_data, std::uint64_t expected_checksum);
chain::Matrix read_replicated_matrix(const std::string& filename, Timer* timer = nullptr,
                                     const std::string& io_phase = "io_B", const std::string& comm_phase = "comm_B");
chain::Matrix read_replicated_matrix_parallel(const std::string& filename, const Partition& col_partition,
                                              Timer* timer = nullptr, const std::string& io_phase = "io_B",
                                              const std::string& comm_phase = "comm_B");
// The row partition must use rank and size from comm.
void write_distributed_matrix(const std::string& filename, const std::vector<double>& local_data,
                              const Partition& part, int cols, MPI_Comm comm);

#endif
