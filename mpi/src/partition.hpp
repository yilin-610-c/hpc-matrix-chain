#ifndef PROJECT2_PARTITION_HPP
#define PROJECT2_PARTITION_HPP

struct Partition {
    int rank;
    int size;
    int m_global;
    int m_local;
    int row_offset;

    Partition(int rank, int size, int m_global);
    static int get_local_rows(int rank, int size, int m_global);
    static int get_row_offset(int rank, int size, int m_global);
};

#endif
