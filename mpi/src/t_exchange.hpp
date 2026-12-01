#ifndef PROJECT2_T_EXCHANGE_HPP
#define PROJECT2_T_EXCHANGE_HPP

#include "partition.hpp"
#include <mpi.h>
#include <cstddef>
#include <vector>

enum class TExchangeMode { X1_REPACK, X2_DERIVED_TYPE };

struct TExchangeResult {
    std::vector<double> T_global;
    double exchange_time = 0;
    double repack_time = 0;
    std::size_t temp_buffer_bytes = 0;
};

TExchangeResult exchange_T_right_order(const std::vector<double>& T_local,
                                       const Partition& k_partition, int p,
                                       TExchangeMode mode, MPI_Comm comm);
#endif
