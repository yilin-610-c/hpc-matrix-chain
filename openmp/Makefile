CXX = g++
CXXFLAGS = -O3 -std=c++17 -Wall -Wextra -Wpedantic
CPPFLAGS = -Isrc
OMPFLAGS = -fopenmp
ARCH ?= -march=native -mprefer-vector-width=512

.PHONY: all test test-io test-gemm test-blocked test-parallel test-cli
all: chain_omp build/io_probe build/chain_demo

build:
	mkdir -p build

.PHONY: FORCE
FORCE:

# Rebuild when switching architecture or compiler flags in the same checkout.
build/.compile-flags: FORCE | build
	@printf '%s\n' '$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(ARCH) $(OMPFLAGS)' > $@.tmp
	@cmp -s $@.tmp $@ || mv $@.tmp $@
	@rm -f $@.tmp

build/io_probe: build/.compile-flags src/matrix.cpp src/matrix.hpp tests/io_probe.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(ARCH) src/matrix.cpp tests/io_probe.cpp -o $@

test-io: build/io_probe
	python3 tests/test_matrix_io.py build/io_probe

COMPUTE_SOURCES = src/matrix.cpp src/gemm.cpp src/chain.cpp src/verify.cpp src/parallel.cpp
COMPUTE_HEADERS = src/matrix.hpp src/gemm.hpp src/chain.hpp src/verify.hpp src/parallel.hpp src/kernel_tiles.hpp src/packed_kernel.hpp

build/chain_demo: build/.compile-flags $(COMPUTE_SOURCES) $(COMPUTE_HEADERS) tests/chain_demo.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(ARCH) $(OMPFLAGS) $(COMPUTE_SOURCES) tests/chain_demo.cpp -o $@

build/test_gemm: build/.compile-flags $(COMPUTE_SOURCES) $(COMPUTE_HEADERS) tests/test_gemm.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(ARCH) $(OMPFLAGS) $(COMPUTE_SOURCES) tests/test_gemm.cpp -o $@

test-gemm: build/test_gemm build/chain_demo
	./build/test_gemm
	python3 tests/test_chain.py build/chain_demo

build/test_blocked: build/.compile-flags $(COMPUTE_SOURCES) $(COMPUTE_HEADERS) tests/test_blocked.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(ARCH) $(OMPFLAGS) $(COMPUTE_SOURCES) tests/test_blocked.cpp -o $@

test-blocked: build/test_blocked
	./build/test_blocked

test: test-io test-gemm test-blocked test-parallel test-cli

chain_omp: build/.compile-flags $(COMPUTE_SOURCES) $(COMPUTE_HEADERS) src/main.cpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(ARCH) $(OMPFLAGS) $(COMPUTE_SOURCES) src/main.cpp -o $@

build/test_parallel: build/.compile-flags $(COMPUTE_SOURCES) $(COMPUTE_HEADERS) tests/test_parallel.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(ARCH) $(OMPFLAGS) $(COMPUTE_SOURCES) tests/test_parallel.cpp -o $@

test-parallel: build/test_parallel
	./build/test_parallel

test-cli: chain_omp
	python3 tests/test_cli.py ./chain_omp

.PHONY: test-correctness test-full test-sanitize
build/compute_probe: build/.compile-flags $(COMPUTE_SOURCES) $(COMPUTE_HEADERS) tests/compute_probe.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(ARCH) $(OMPFLAGS) $(COMPUTE_SOURCES) tests/compute_probe.cpp -o $@

test-correctness: chain_omp build/compute_probe
	python3 tests/test_correctness.py --report build/correctness/quick.json

test: test-correctness

test-full: test
	python3 tests/test_correctness.py --profile full --report build/correctness/full.json

# Separate binaries: instrumented code must never enter benchmark measurements.
test-sanitize: | build
	$(CXX) $(CPPFLAGS) -O1 -g -std=c++17 $(ARCH) -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie -no-pie src/matrix.cpp tests/test_v3_alignment.cpp -o build/test_v3_alignment_sanitize
	ASAN_OPTIONS=detect_leaks=0 ./build/test_v3_alignment_sanitize
	$(CXX) $(CPPFLAGS) -O1 -g -std=c++17 $(ARCH) $(OMPFLAGS) -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie -no-pie $(COMPUTE_SOURCES) tests/test_parallel.cpp -o build/test_parallel_sanitize
	ASAN_OPTIONS=detect_leaks=0 ./build/test_parallel_sanitize
	$(CXX) $(CPPFLAGS) -O1 -g -std=c++17 $(ARCH) $(OMPFLAGS) -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie -no-pie $(COMPUTE_SOURCES) tests/test_blocked.cpp -o build/test_blocked_sanitize
	ASAN_OPTIONS=detect_leaks=0 ./build/test_blocked_sanitize
	$(CXX) $(CPPFLAGS) -O1 -g -std=c++17 $(ARCH) $(OMPFLAGS) -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie -no-pie $(COMPUTE_SOURCES) tests/test_v2_kernels.cpp -o build/test_v2_kernels_sanitize
	ASAN_OPTIONS=detect_leaks=0 ./build/test_v2_kernels_sanitize
	$(CXX) $(CPPFLAGS) -O1 -g -std=c++17 $(ARCH) $(OMPFLAGS) -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie -no-pie $(COMPUTE_SOURCES) tests/test_v3_packed.cpp -o build/test_v3_packed_sanitize
	ASAN_OPTIONS=detect_leaks=0 ./build/test_v3_packed_sanitize
	$(CXX) $(CPPFLAGS) -O1 -g -std=c++17 $(ARCH) $(OMPFLAGS) -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie -no-pie $(COMPUTE_SOURCES) tests/test_v3_split_plan.cpp -o build/test_v3_split_plan_sanitize
	ASAN_OPTIONS=detect_leaks=0 ./build/test_v3_split_plan_sanitize
	$(CXX) $(CPPFLAGS) -O1 -g -std=c++17 $(ARCH) $(OMPFLAGS) -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie -no-pie $(COMPUTE_SOURCES) tests/test_v3_split.cpp -o build/test_v3_split_sanitize
	ASAN_OPTIONS=detect_leaks=0 ./build/test_v3_split_sanitize

.PHONY: test-generator
test-generator:
	python3 tests/test_generator.py

test: test-generator

.PHONY: test-v2 test-v2-full test-v2-course
build/test_v2_kernels: build/.compile-flags $(COMPUTE_SOURCES) $(COMPUTE_HEADERS) tests/test_v2_kernels.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(ARCH) $(OMPFLAGS) $(COMPUTE_SOURCES) tests/test_v2_kernels.cpp -o $@

test-v2: chain_omp build/bench_chain build/test_v2_kernels
	./build/test_v2_kernels
	python3 tests/test_v2_variants.py

test-v2-full: chain_omp build/bench_chain build/test_v2_kernels
	./build/test_v2_kernels
	python3 tests/test_v2_variants.py --profile full

test-v2-course: chain_omp build/bench_chain
	@test -n "$(COURSE_ZIP)" || { echo "Set COURSE_ZIP=/path/to/Project1_Test_Samples.zip"; exit 1; }
	python3 tests/test_v2_variants.py --course-zip "$(COURSE_ZIP)"

.PHONY: test-release-cli
test-release-cli: chain_omp
	python3 tests/test_release_cli.py


test: test-v2
test: test-release-cli

test-full: test-v2-full

.PHONY: bench
bench: build/bench_chain
build/bench_chain: build/.compile-flags $(COMPUTE_SOURCES) $(COMPUTE_HEADERS) bench/bench_chain.cpp Makefile | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(ARCH) $(OMPFLAGS) $(COMPUTE_SOURCES) bench/bench_chain.cpp -o $@

.PHONY: test-v3-cli
test-v3-cli: chain_omp build/bench_chain
	python3 tests/test_v3_cli.py
	python3 tests/test_v3_reference.py

test: test-v3-cli

.PHONY: test-v3-packed
build/test_v3_packed: build/.compile-flags $(COMPUTE_SOURCES) $(COMPUTE_HEADERS) tests/test_v3_packed.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(ARCH) $(OMPFLAGS) $(COMPUTE_SOURCES) tests/test_v3_packed.cpp -o $@

test-v3-packed: build/test_v3_packed
	./build/test_v3_packed

test: test-v3-packed

.PHONY: test-v3-split-plan
build/test_v3_split_plan: build/.compile-flags $(COMPUTE_SOURCES) $(COMPUTE_HEADERS) tests/test_v3_split_plan.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(ARCH) $(OMPFLAGS) $(COMPUTE_SOURCES) tests/test_v3_split_plan.cpp -o $@

test-v3-split-plan: build/test_v3_split_plan
	./build/test_v3_split_plan

test: test-v3-split-plan

.PHONY: test-v3-split
build/test_v3_split: build/.compile-flags $(COMPUTE_SOURCES) $(COMPUTE_HEADERS) tests/test_v3_split.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(ARCH) $(OMPFLAGS) $(COMPUTE_SOURCES) tests/test_v3_split.cpp -o $@

test-v3-split: build/test_v3_split chain_omp build/bench_chain
	./build/test_v3_split
	python3 tests/test_v3_split_cli.py

test: test-v3-split

.PHONY: test-v3-alignment
build/test_v3_alignment: build/.compile-flags src/matrix.cpp src/matrix.hpp tests/test_v3_alignment.cpp | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $(ARCH) src/matrix.cpp tests/test_v3_alignment.cpp -o $@

test-v3-alignment: build/test_v3_alignment
	./build/test_v3_alignment

test: test-v3-alignment
