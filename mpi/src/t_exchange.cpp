#include "t_exchange.hpp"
#include "mpi_io.hpp"

#include <stdexcept>

namespace {
struct Datatype {
    MPI_Datatype value = MPI_DATATYPE_NULL;
    ~Datatype() { if (value != MPI_DATATYPE_NULL) MPI_Type_free(&value); }
};

void make_rows(int columns, int stride, Datatype& resized) {
    Datatype vector;
    if (MPI_Type_vector(columns, 1, stride, MPI_DOUBLE, &vector.value) != MPI_SUCCESS ||
        MPI_Type_create_resized(vector.value, 0, sizeof(double), &resized.value) != MPI_SUCCESS ||
        MPI_Type_commit(&resized.value) != MPI_SUCCESS)
        throw std::runtime_error("cannot create T exchange datatype");
}
}

TExchangeResult exchange_T_right_order(const std::vector<double>& local, const Partition& part,
                                       int p, TExchangeMode mode, MPI_Comm comm) {
    int rank, size;
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    const bool valid = part.rank == rank && part.size == size && p > 0 &&
        fits_mpi_matrix(part.m_global, p) &&
        part.m_local == Partition::get_local_rows(rank, size, part.m_global) &&
        part.row_offset == Partition::get_row_offset(rank, size, part.m_global) &&
        local.size() == static_cast<std::size_t>(part.m_local) * p;
    if (!checkpoint_ready(valid, comm)) throw std::invalid_argument("invalid T exchange partition or dimensions");
    int config[3] = {part.m_global, p, static_cast<int>(mode)};
    MPI_Bcast(config, 3, MPI_INT, 0, comm);
    if (!checkpoint_ready(config[0] == part.m_global && config[1] == p &&
                          config[2] == static_cast<int>(mode) &&
                          (mode == TExchangeMode::X1_REPACK || mode == TExchangeMode::X2_DERIVED_TYPE), comm))
        throw std::invalid_argument("T exchange configuration differs across ranks");

    TExchangeResult result;
    std::vector<double> packed;
    std::vector<int> counts, offsets;
    Datatype send, recv;
    prepare_collectively(comm, [&] {
        result.T_global.resize(static_cast<std::size_t>(part.m_global) * p);
        counts.resize(size);
        offsets.resize(size);
        const int scale = mode == TExchangeMode::X1_REPACK ? p : 1;
        for (int r = 0; r < size; ++r) {
            counts[r] = Partition::get_local_rows(r, size, part.m_global) * scale;
            offsets[r] = Partition::get_row_offset(r, size, part.m_global) * scale;
        }
        if (mode == TExchangeMode::X1_REPACK) {
            packed.resize(result.T_global.size());
            result.temp_buffer_bytes = packed.size() * sizeof(double);
        } else {
            if (part.m_local) make_rows(p, part.m_local, send);
            make_rows(p, part.m_global, recv);
        }
    });

    double dummy = 0;
    const double start = MPI_Wtime();
    int rc;
    if (mode == TExchangeMode::X1_REPACK) {
        rc = MPI_Allgatherv(local.empty() ? &dummy : local.data(), static_cast<int>(local.size()), MPI_DOUBLE,
                           packed.data(), counts.data(), offsets.data(), MPI_DOUBLE, comm);
    } else {
        // Counts/displacements are rows; resized extent advances exactly one double.
        rc = MPI_Allgatherv(local.empty() ? &dummy : local.data(), part.m_local,
                           part.m_local ? send.value : MPI_DOUBLE, result.T_global.data(),
                           counts.data(), offsets.data(), recv.value, comm);
    }
    result.exchange_time = MPI_Wtime() - start;
    if (!checkpoint_ready(rc == MPI_SUCCESS, comm)) throw std::runtime_error("T Allgatherv failed");
    if (mode == TExchangeMode::X1_REPACK) {
        const double begin = MPI_Wtime();
        for (int r = 0; r < size; ++r) {
            const int rows = counts[r] / p;
            const int offset = offsets[r] / p;
            for (int j = 0; j < p; ++j)
                for (int i = 0; i < rows; ++i)
                    result.T_global[offset + i + j * part.m_global] = packed[offsets[r] + i + j * rows];
        }
        result.repack_time = MPI_Wtime() - begin;
    }
    return result;
}
