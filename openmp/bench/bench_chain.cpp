// Measurement adapter for the v2 run_chain variants.
#include "chain.hpp"
#include "verify.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/resource.h>

using Clock = std::chrono::steady_clock;

namespace {
int number(const std::string& value, bool zero = false) {
    int result = 0;
    const auto parsed = std::from_chars(value.data(), value.data() + value.size(), result);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size() ||
        result < (zero ? 0 : 1)) {
        throw std::runtime_error("invalid benchmark integer: " + value);
    }
    return result;
}
std::string get(const std::map<std::string, std::string>& args,
                const char* name, const char* fallback = "") {
    const auto it = args.find(name);
    if (it != args.end()) return it->second;
    if (*fallback) return fallback;
    throw std::runtime_error(std::string("missing option ") + name);
}
}  // namespace

int main(int argc, char** argv) {
    try {
        std::map<std::string, std::string> args;
        for (int i = 1; i < argc; i += 2) {
            if (i + 1 == argc || !args.emplace(argv[i], argv[i + 1]).second)
                throw std::runtime_error("missing/duplicate option");
        }
        for (const auto& entry : args) {
            const std::string allowed =
                " --split --kernel --A --B --C --impl --assoc --block --threads --schedule --warmups --repeats --batch --memory-only --reference --reference-block --reference-file ";
            if (allowed.find(" " + entry.first + " ") == std::string::npos)
                throw std::runtime_error("unknown option " + entry.first);
        }
        const auto impl_text = get(args, "--impl");
        const auto impl = chain::parse_implementation(impl_text);
        const auto kernel = chain::parse_kernel(get(args, "--kernel",
            impl == chain::Implementation::naive ? "original" : "packed"));
        const auto assoc = chain::parse_association(get(args, "--assoc"));
        chain::RunConfig config{impl, kernel, assoc};
        if (impl == chain::Implementation::naive) {
            if (args.count("--block")) throw std::runtime_error("naive does not accept --block");
        } else {
            config.block = static_cast<std::size_t>(number(get(args, "--block")));
        }
        config.parallel.threads = number(get(args, "--threads", "1"));
        config.parallel.schedule = chain::parse_schedule(get(args, "--schedule", "static"));
        config.parallel.split = chain::parse_split_mode(get(args, "--split", "auto"));
        if (impl != chain::Implementation::omp) {
            if (args.count("--split")) throw std::runtime_error("--split applies only to OpenMP");
            if (config.parallel.threads != 1 ||
                config.parallel.schedule.kind != chain::ScheduleKind::static_schedule ||
                config.parallel.schedule.chunk != 0)
                throw std::runtime_error("serial/naive require one thread and static schedule");
        }
        const int warmups = number(get(args, "--warmups"), true);
        const int repeats = number(get(args, "--repeats"));
        const int batch = number(get(args, "--batch"));
        const int memory = number(get(args, "--memory-only"), true);
        if (memory > 1) throw std::runtime_error("memory-only must be 0 or 1");

        const auto A = chain::read_matrix(get(args, "--A"));
        const auto B = chain::read_matrix(get(args, "--B"));
        const auto C = chain::read_matrix(get(args, "--C"));
        const auto plan = chain::plan_chain(A.rows, A.cols, B.cols, C.cols, assoc);
        const auto compute = [&](chain::RunStats& stats) {
            return chain::run_chain(A, B, C, config, &stats);
        };
        const std::string extra =
            ",\"schema\":\"v2\",\"implementation\":\"" + impl_text +
            "\",\"kernel\":\"" + chain::kernel_name(kernel) + "\"";
        std::cout << std::setprecision(17);
        if (memory) {
            chain::RunStats stats{};
            const auto D = compute(stats);
            rusage usage{};
            if (getrusage(RUSAGE_SELF, &usage) != 0) throw std::runtime_error("getrusage failed");
            std::cout << "{\"phase\":\"memory\"" << extra
                      << ",\"peak_rss_kib\":" << usage.ru_maxrss
                      << ",\"first_split\":" << stats.first_split
                      << ",\"second_split\":" << stats.second_split
                      << ",\"actual_first\":" << stats.first_threads
                      << ",\"actual_second\":" << stats.second_threads
                      << ",\"checksum\":\"" << chain::matrix_checksum(D) << "\"}\n" << std::flush;
            return 0;
        }

        const bool naive_self = impl == chain::Implementation::naive &&
                                kernel == chain::Kernel::original;
        const std::string reference_name = get(args, "--reference",
            naive_self ? "serial/original" : "naive/original");
        chain::RunConfig reference_config{chain::Implementation::naive,
                                          chain::Kernel::original, plan.selected};
        if (reference_name == "serial/original" || reference_name == "serial/contiguous") {
            reference_config.implementation = chain::Implementation::serial;
            reference_config.kernel = reference_name == "serial/original"
                ? chain::Kernel::original : chain::Kernel::contiguous;
            reference_config.block = static_cast<std::size_t>(number(get(args, "--reference-block", "16")));
        } else if (reference_name != "naive/original" || args.count("--reference-block")) {
            throw std::runtime_error("reference must be naive/original or serial/original|contiguous; serial reference needs a block");
        }
        if (reference_config.implementation == impl && reference_config.kernel == kernel) {
            throw std::runtime_error("benchmark candidate cannot verify itself");
        }
        const auto reference_start = Clock::now();
        const auto reference = args.count("--reference-file")
            ? chain::read_matrix(get(args, "--reference-file"))
            : chain::run_chain(A, B, C, reference_config);
        const auto reference_checksum = chain::matrix_checksum(reference);
        const double reference_seconds =
            std::chrono::duration<double>(Clock::now() - reference_start).count();
        const std::string reference_extra =
            ",\"reference\":\"" + reference_name + "\",\"reference_block\":" +
            std::to_string(reference_config.block) + ",\"reference_checksum\":\"" +
            std::to_string(reference_checksum) + "\"";
        for (int trial = -warmups; trial < repeats; ++trial) {
            double seconds = 0, first_seconds = 0, second_seconds = 0;
            long double residual = 0;
            chain::RunStats stats{};
            std::uint64_t checksum = 0;
            for (int b = 0; b < batch; ++b) {
                const auto start = Clock::now();
                const auto D = compute(stats);
                const auto stop = Clock::now();
                seconds += std::chrono::duration<double>(stop - start).count();
                first_seconds += stats.first_seconds;
                second_seconds += stats.second_seconds;
                const auto verified = chain::verify_result(D, reference);
                if (!verified.passed) throw std::runtime_error("benchmark output failed same-association verification");
                if (stats.first_threads != config.parallel.threads ||
                    stats.second_threads != config.parallel.threads)
                    throw std::runtime_error("actual team differs from requested team");
                residual = std::max(residual, verified.residual);
                checksum = chain::matrix_checksum(D);
            }
            std::cout << "{\"phase\":\"" << (trial < 0 ? "warmup" : "measure")
                      << "\",\"repeat\":" << trial << extra << reference_extra
                      << ",\"seconds\":" << seconds / batch << ",\"batch\":" << batch
                      << ",\"first_seconds\":" << first_seconds / batch
                      << ",\"second_seconds\":" << second_seconds / batch
                      << ",\"residual\":" << residual
                      << ",\"first_split\":" << stats.first_split
                      << ",\"second_split\":" << stats.second_split
                      << ",\"actual_first\":" << stats.first_threads
                      << ",\"actual_second\":" << stats.second_threads
                      << ",\"selected\":\"" << chain::association_name(plan.selected)
                      << "\",\"left_flops\":" << plan.left_flops
                      << ",\"right_flops\":" << plan.right_flops
                      << ",\"reference_seconds\":" << reference_seconds
                      << ",\"checksum\":\"" << checksum << "\"}\n" << std::flush;
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "BENCH_ERROR: " << error.what() << '\n';
        return 1;
    }
}
