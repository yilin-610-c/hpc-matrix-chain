#ifndef PROJECT2_CLI_HPP
#define PROJECT2_CLI_HPP

#include <string>

struct ProgramArgs {
    std::string impl;
    std::string order;
    std::string io_mode;
    std::string replicated_io = "root";
    std::string t_exchange = "x1";
    std::string shm_t_write = "copy";
    int virtual_nodes = 1;
    std::string file_A, file_B, file_C, file_D;
    int block_size = 0;
    int num_threads = 1;
    std::string schedule = "static";
    bool help = false;

    ProgramArgs() = default;
};

ProgramArgs parse_args(int argc, char** argv);
void print_help();

#endif  // PROJECT2_CLI_HPP
