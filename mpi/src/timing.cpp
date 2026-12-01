#include "timing.hpp"
#include "mpi_io.hpp"

#include <algorithm>
#include <iomanip>
#include <iostream>
#include <stdexcept>

Timer::Timer(MPI_Comm comm) : comm_(comm) {
    // Preallocate the driver schema before timed work or dependent collectives.
    prepare_collectively(comm_, [&] {
        for (const char* name : {"open_header", "io_A", "io_B", "io_C", "comm_B", "comm_C",
                                 "checksum", "allocation", "gemm1", "t_comm", "t_repack",
                                 "t_setup", "gemm2", "sync", "io_D", "other", "compute",
                                 "t_exchange", "e2e"}) {
            events_.push_back({name, 0});
            start_times_.emplace(name, -1);
        }
    });
}

void Timer::start(const std::string& name) {
    auto it = start_times_.find(name);
    if (it == start_times_.end()) {
        events_.push_back({name, 0});
        it = start_times_.emplace(name, -1).first;
    }
    if (it->second >= 0) throw std::logic_error("timer already running: " + name);
    it->second = MPI_Wtime();
}

void Timer::add(const std::string& name, double seconds) {
    auto it = std::find_if(events_.begin(), events_.end(), [&](const TimingEvent& e) { return e.name == name; });
    if (it == events_.end()) throw std::logic_error("unknown timer: " + name);
    it->time += seconds;
}

void Timer::stop(const std::string& name) {
    const double end = MPI_Wtime();
    auto it = start_times_.find(name);
    if (it == start_times_.end() || it->second < 0) throw std::logic_error("timer not running: " + name);
    add(name, end - it->second);
    it->second = -1;
}

void Timer::sync_start(const std::string& name) {
    const double begin = MPI_Wtime();
    MPI_Barrier(comm_);
    add("sync", MPI_Wtime() - begin);
    start(name);
}

void Timer::sync_stop(const std::string& name) {
    stop(name);
    const double begin = MPI_Wtime();
    MPI_Barrier(comm_);
    add("sync", MPI_Wtime() - begin);
}

const std::vector<TimingEvent>& Timer::events() const { return events_; }

void Timer::gather_and_print(int rank, int size) {
    std::string schema, root;
    prepare_collectively(comm_, [&] {
        for (const auto& e : events_) schema += e.name + '\n';
        for (const auto& entry : start_times_)
            if (entry.second >= 0) throw std::logic_error("unfinished timer");
        if (rank == 0) root = schema;
    });
    int length = static_cast<int>(root.size());
    MPI_Bcast(&length, 1, MPI_INT, 0, comm_);
    prepare_collectively(comm_, [&] { root.resize(length); });
    MPI_Bcast(root.data(), length, MPI_CHAR, 0, comm_);
    if (!checkpoint_ready(root == schema, comm_)) throw std::logic_error("timing schemas differ across ranks");
    if (rank == 0)
        std::cout << "=== Timing Summary (seconds) ===\nPhase              Min             Mean            Max\n";
    for (const auto& e : events_) {
        double lo, hi, sum;
        MPI_Reduce(&e.time, &lo, 1, MPI_DOUBLE, MPI_MIN, 0, comm_);
        MPI_Reduce(&e.time, &hi, 1, MPI_DOUBLE, MPI_MAX, 0, comm_);
        MPI_Reduce(&e.time, &sum, 1, MPI_DOUBLE, MPI_SUM, 0, comm_);
        if (rank == 0)
            std::cout << std::left << std::setw(19) << e.name << std::scientific << std::setprecision(9)
                      << lo << " " << sum / size << " " << hi << '\n';
    }
    if (rank == 0) std::cout << "Timing aggregates: compute, t_exchange, e2e overlap leaf phases.\n";
}
