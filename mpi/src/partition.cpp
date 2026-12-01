#include "partition.hpp"

#include <algorithm>
#include <stdexcept>

namespace {
void validate(int rank, int size, int rows) {
    if (rank < 0 || rank >= size || rows < 0)
        throw std::invalid_argument("invalid row partition");
}
}

int Partition::get_local_rows(int rank, int size, int m_global) {
    validate(rank, size, m_global);
    // Balance row-wise GEMM work by giving one extra row to each of the first
    // remainder ranks: 10 rows / 4 ranks becomes 3, 3, 2, 2. Counts differ by at
    // most one. If rows < ranks, trailing ranks own zero rows but still join MPI
    // collectives; an empty data block does not mean leaving the communicator.
    return m_global / size + (rank < m_global % size);
}

int Partition::get_row_offset(int rank, int size, int m_global) {
    validate(rank, size, m_global);
    // Sum all preceding base blocks and their extra rows. This makes ownership
    // contiguous and disjoint, so every global row is read/written exactly once.
    return rank * (m_global / size) + std::min(rank, m_global % size);
}

Partition::Partition(int rank, int size, int m_global)
    : rank(rank), size(size), m_global(m_global),
      m_local(get_local_rows(rank, size, m_global)),
      row_offset(get_row_offset(rank, size, m_global)) {}
