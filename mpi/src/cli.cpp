#include "cli.hpp"
#include "parallel.hpp"

#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string_view>

namespace {

int positive_int(const std::string& flag, std::string_view value) {
    int number = 0;
    const char* end = value.data() + value.size();
    const auto parsed = std::from_chars(value.data(), end, number);
    if (parsed.ec != std::errc{} || parsed.ptr != end || number <= 0) {
        throw std::invalid_argument(flag + " requires a positive integer");
    }
    return number;
}

void require_flag(bool present, const char* flag) {
    if (!present) {
        throw std::invalid_argument(std::string("missing required option ") + flag);
    }
}

}  // namespace

ProgramArgs parse_args(int argc, char** argv) {
    ProgramArgs args;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc || argv[i + 1][0] == '\0' ||
                std::string_view(argv[i + 1]).substr(0, 2) == "--") {
                throw std::invalid_argument("missing value for " + flag);
            }
            return argv[++i];
        };

        if (flag == "--help") {
            args.help = true;
            return args;
        } else if (flag == "--impl") {
            args.impl = value();
            if (args.impl != "mpi" && args.impl != "hybrid" && args.impl != "shm") {
                throw std::invalid_argument("--impl must be mpi, hybrid, or shm");
            }
        } else if (flag == "--order") {
            args.order = value();
            if (args.order != "left" && args.order != "right" && args.order != "auto") {
                throw std::invalid_argument("--order must be left, right, or auto");
            }
        } else if (flag == "--io") {
            args.io_mode = value();
            if (args.io_mode != "independent" && args.io_mode != "collective") {
                throw std::invalid_argument("--io must be independent or collective");
            }
        } else if (flag == "--replicated-io") {
            args.replicated_io = value();
            if (args.replicated_io != "root" && args.replicated_io != "parallel")
                throw std::invalid_argument("--replicated-io must be root or parallel");
        } else if (flag == "--t-exchange") {
            args.t_exchange = value();
            if (args.t_exchange != "x1" && args.t_exchange != "x2")
                throw std::invalid_argument("--t-exchange must be x1 or x2");
        } else if (flag == "--shm-t-write") {
            args.shm_t_write = value();
            if (args.shm_t_write != "copy" && args.shm_t_write != "direct")
                throw std::invalid_argument("--shm-t-write must be copy or direct");
        } else if (flag == "--virtual-nodes") {
            args.virtual_nodes = positive_int(flag, value());
        } else if (flag == "--A") {
            args.file_A = value();
        } else if (flag == "--B") {
            args.file_B = value();
        } else if (flag == "--C") {
            args.file_C = value();
        } else if (flag == "--D") {
            args.file_D = value();
        } else if (flag == "--block") {
            args.block_size = positive_int(flag, value());
        } else if (flag == "--threads") {
            args.num_threads = positive_int(flag, value());
        } else if (flag == "--schedule") {
            args.schedule = value();
            chain::parse_schedule(args.schedule);
        } else {
            throw std::invalid_argument("unknown option '" + flag + "'");
        }
    }

    require_flag(!args.impl.empty(), "--impl");
    require_flag(!args.order.empty(), "--order");
    require_flag(!args.io_mode.empty(), "--io");
    require_flag(!args.file_A.empty(), "--A");
    require_flag(!args.file_B.empty(), "--B");
    require_flag(!args.file_C.empty(), "--C");
    require_flag(!args.file_D.empty(), "--D");
    require_flag(args.block_size > 0, "--block");
    return args;
}

void print_help() {
    std::cout << R"(Usage: chain_mpi --impl MODE --order ORDER --io MODE --A FILE --B FILE --C FILE --D FILE --block N [options]
MPI implementations of the matrix chain D = A * B * C.

  --impl mpi|hybrid|shm          Implementation
  --order left|right|auto        Matrix multiplication order
  --io independent|collective    MPI file access mode
  --replicated-io root|parallel  Replicated operands: root read/Bcast or column read/Allgatherv
  --t-exchange x1|x2            Right-order exchange: repack or derived datatype
  --shm-t-write copy|direct     Shared T: local compute/copy or direct GEMM (default copy)
  --virtual-nodes N             SHM correctness testing: subdivide each physical node (default 1)
  --A FILE --B FILE --C FILE     Input matrix paths
  --D FILE                       Output matrix path
  --block N                      Positive block size
  --threads N                    Positive thread count per hybrid rank (default 1)
  --schedule KIND[,CHUNK]        Hybrid schedule (default static)
                                 KIND is static, dynamic, or guided. CHUNK is a positive integer.
  --help                         Show this help and exit

Example:
  mpirun -np 2 ./chain_mpi --impl mpi --order left --io independent --A A.bin --B B.bin --C C.bin --D D.bin --block 128
)";
}
