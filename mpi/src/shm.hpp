#ifndef PROJECT2_SHM_HPP
#define PROJECT2_SHM_HPP

#include "mpi_io.hpp"
#include <cstddef>
#include <vector>

class SharedWindow {
public:
    SharedWindow() = default;
    ~SharedWindow();
    SharedWindow(const SharedWindow&) = delete;
    SharedWindow& operator=(const SharedWindow&) = delete;
    void allocate(std::size_t elements, MPI_Comm node, MPI_Comm world);
    void sync();
    void release();
    double* data() const { return base_; }
    std::size_t bytes() const { return elements_ * sizeof(double); }
private:
    MPI_Win win_ = MPI_WIN_NULL;
    MPI_Comm node_ = MPI_COMM_NULL, world_ = MPI_COMM_NULL;
    double* base_ = nullptr;
    std::size_t elements_ = 0;
    bool locked_ = false;
};

class SharedOperandStore {
public:
    explicit SharedOperandStore(MPI_Comm world, int virtual_nodes = 1);
    ~SharedOperandStore();
    SharedOperandStore(const SharedOperandStore&) = delete;
    SharedOperandStore& operator=(const SharedOperandStore&) = delete;
    void allocate_B(int k, int n);
    void allocate_C(int n, int p);
    void allocate_T(int k, int p);
    double* B_ptr() const { return b_.data(); }
    double* C_ptr() const { return c_.data(); }
    double* T_ptr() const { return t_.data(); }
    void read_B(const std::string& path, int k, int n, Timer& timer);
    void read_C(const std::string& path, int n, int p, Timer& timer);
    void publish_T_copy(const std::vector<double>& local, const Partition& part, int p, Timer& timer);
    void publish_T_direct(const Partition& part, int p, Timer& timer);
    void print_memory_summary() const;
private:
    void allocate(SharedWindow& window, int rows, int cols);
    void read_operand(SharedWindow& window, const std::string& path, int rows, int cols,
                      Timer& timer, const std::string& io_phase, const std::string& comm_phase);
    MPI_Comm world_, node_ = MPI_COMM_NULL, leaders_ = MPI_COMM_NULL;
    int rank_ = 0, size_ = 0, node_rank_ = 0;
    std::vector<int> owners_, leaders_world_;
    SharedWindow b_, c_, t_;
};

void report_process_memory(MPI_Comm world);
#endif
