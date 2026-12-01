#ifndef PROJECT2_TIMING_HPP
#define PROJECT2_TIMING_HPP

#include <mpi.h>
#include <map>
#include <string>
#include <vector>

struct TimingEvent {
    std::string name;
    double time;
};

class Timer {
public:
    explicit Timer(MPI_Comm comm);
    void start(const std::string& name);
    void stop(const std::string& name);
    void add(const std::string& name, double seconds);
    void sync_start(const std::string& name);
    void sync_stop(const std::string& name);
    const std::vector<TimingEvent>& events() const;
    void gather_and_print(int rank, int size);

private:
    MPI_Comm comm_;
    std::vector<TimingEvent> events_;
    std::map<std::string, double> start_times_;
};

#endif
