#include "chain.hpp"
#include "verify.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <exception>
#include <iomanip>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {

constexpr const char* usage =
    "Usage: ./chain_omp --A FILE --B FILE --C FILE --D FILE "
    "[--impl naive|serial|omp] [--kernel original|contiguous|packed] "
    "[--assoc left|right|auto] [--block B] [--threads T] "
    "[--split auto|off] [--schedule static|dynamic|guided[,chunk]] [--verify none|naive] [--repeat N]\n"
    "Blocked modes require --block; OpenMP also requires --threads. "
    "Kernel defaults to packed for blocked modes and original for naive. "
    "Verification defaults to none; repeat defaults to 1.\n";

template <class Integer>
Integer positive_integer(const std::string& value, const std::string& name) {
    Integer number = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), number);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() || number == 0) {
        throw std::runtime_error(name + " must be a positive integer in range");
    }
    if constexpr (std::is_signed<Integer>::value) {
        if (number < 0) throw std::runtime_error(name + " must be positive");
    }
    return number;
}

std::map<std::string, std::string> parse_arguments(int argc, char** argv) {
    std::map<std::string, std::string> options = {
        {"--A", ""}, {"--B", ""}, {"--C", ""}, {"--D", ""},
        {"--impl", ""}, {"--kernel", ""}, {"--assoc", ""}, {"--block", ""},
        {"--split", ""}, {"--threads", ""}, {"--schedule", ""}, {"--verify", ""}, {"--repeat", ""}};
    for (int i = 1; i < argc; i += 2) {
        const std::string name = argv[i];
        const auto it = options.find(name);
        if (it == options.end()) throw std::runtime_error("unknown argument: " + name);
        if (!it->second.empty()) throw std::runtime_error("duplicate argument: " + name);
        if (i + 1 >= argc || std::string(argv[i + 1]).rfind("--", 0) == 0 ||
            std::string(argv[i + 1]).empty()) {
            throw std::runtime_error("missing value for " + name);
        }
        it->second = argv[i + 1];
    }
    for (const char* name : {"--A", "--B", "--C", "--D"}) {
        if (options.at(name).empty()) throw std::runtime_error(std::string("missing required argument: ") + name);
    }
    return options;
}

std::string optional(const std::map<std::string, std::string>& args,
                     const char* name, const char* fallback) {
    const auto& value = args.at(name);
    return value.empty() ? fallback : value;
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const auto mid = values.size() / 2;
    return values.size() % 2 ? values[mid] : (values[mid - 1] + values[mid]) / 2;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc == 2 && std::string(argv[1]) == "--help") {
            std::cout << usage;
            return 0;
        }
        const auto args = parse_arguments(argc, argv);
        const auto implementation = chain::parse_implementation(optional(args, "--impl", "omp"));
        const auto kernel = chain::parse_kernel(optional(
            args, "--kernel", implementation == chain::Implementation::naive ? "original" : "packed"));
        const auto association = chain::parse_association(optional(args, "--assoc", "auto"));
        const auto repeats = positive_integer<std::size_t>(optional(args, "--repeat", "1"), "repeat");
        const auto verification = optional(args, "--verify", "none");
        if (verification != "none" && verification != "naive") {
            throw std::runtime_error("verify must be none or naive");
        }
        if (verification == "naive" && implementation == chain::Implementation::naive &&
            kernel == chain::Kernel::original) {
            throw std::runtime_error("naive/original cannot verify against itself; use an external reference");
        }

        chain::RunConfig config{implementation, kernel, association};
        if (implementation == chain::Implementation::naive) {
            if (!args.at("--block").empty()) throw std::runtime_error("naive does not accept --block");
        } else {
            if (args.at("--block").empty()) throw std::runtime_error("blocked implementation requires --block");
            config.block = positive_integer<std::size_t>(args.at("--block"), "block");
        }
        if (implementation == chain::Implementation::omp) {
            if (args.at("--threads").empty()) throw std::runtime_error("OpenMP requires --threads");
            config.parallel.threads = positive_integer<int>(args.at("--threads"), "threads");
            config.parallel.schedule = chain::parse_schedule(optional(args, "--schedule", "static"));
            config.parallel.split = chain::parse_split_mode(optional(args, "--split", "auto"));
        } else {
            if (!args.at("--threads").empty() &&
                positive_integer<int>(args.at("--threads"), "threads") != 1) {
                throw std::runtime_error("serial and naive require one thread");
            }
            if (!args.at("--split").empty()) throw std::runtime_error("--split applies only to OpenMP");
            if (!args.at("--schedule").empty()) {
                throw std::runtime_error("--schedule applies only to OpenMP");
            }
        }

        const auto A = chain::read_matrix(args.at("--A"));
        const auto B = chain::read_matrix(args.at("--B"));
        const auto C = chain::read_matrix(args.at("--C"));
        chain::RunStats stats{};
        std::vector<double> samples, first_samples, second_samples;
        samples.reserve(repeats);
        first_samples.reserve(repeats);
        second_samples.reserve(repeats);
        std::optional<chain::Matrix> last;
        if (implementation == chain::Implementation::omp)
            chain::warm_up_openmp(config.parallel.threads);
        for (std::size_t trial = 0; trial < repeats; ++trial) {
            const auto start = std::chrono::steady_clock::now();
            auto result = chain::run_chain(A, B, C, config, &stats);
            const auto stop = std::chrono::steady_clock::now();
            samples.push_back(std::chrono::duration<double>(stop - start).count());
            first_samples.push_back(stats.first_seconds);
            second_samples.push_back(stats.second_seconds);
            last = std::move(result);
        }
        const auto& D = *last;
        const auto plan = chain::plan_chain(A.rows, A.cols, B.cols, C.cols, association);
        std::cout << std::setprecision(17)
                  << "CONFIG impl=" << chain::implementation_name(implementation)
                  << " kernel=" << chain::kernel_name(kernel)
                  << " verify=" << verification << '\n'
                  << "ASSOC requested=" << chain::association_name(association)
                  << " selected=" << chain::association_name(stats.selected)
                  << " left_flops=" << plan.left_flops << " right_flops=" << plan.right_flops << '\n'
                  << "OPENMP requested_threads=" << config.parallel.threads
                  << " actual_first=" << stats.first_threads << " actual_second=" << stats.second_threads
                  << " schedule=" << (implementation == chain::Implementation::omp
                                         ? chain::schedule_name(config.parallel.schedule) : "none")
                  << " block=" << (implementation == chain::Implementation::naive
                                      ? "none" : std::to_string(config.block)) << '\n'
                  << "SPLIT first=" << stats.first_split << " second=" << stats.second_split
                  << " mode=" << chain::split_mode_name(config.parallel.split) << '\n'
                  << "TIME chain_seconds=" << median(samples) << '\n'
                  << "STAGES first_seconds=" << median(first_samples)
                  << " second_seconds=" << median(second_samples) << '\n';
        std::cout << "TIME_SAMPLES ";
        for (std::size_t i = 0; i < samples.size(); ++i)
            std::cout << (i ? "," : "") << samples[i];
        std::cout << '\n';

        if (verification == "naive") {
            const auto reference = chain::chain_naive(A, B, C, stats.selected);
            const auto result = chain::verify_result(D, reference);
            chain::print_verification(std::cout, result);
            if (!result.passed) return 2;
        } else {
            for (double value : D.data) {
                if (!std::isfinite(value)) {
                    std::cout << "VERIFY_FAIL reason=nonfinite_output\n";
                    return 2;
                }
            }
            std::cout << "VERIFY_SKIPPED mode=none (use an external reference)\n";
        }
        chain::write_matrix(args.at("--D"), D);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "ERROR: " << error.what() << '\n';
        return 1;
    }
}
