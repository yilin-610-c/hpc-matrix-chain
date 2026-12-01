CXX = mpicxx
CXXFLAGS = -std=c++17 -O3 -fopenmp -Isrc/kernel
ARCH =
LDFLAGS =

SOURCES := src/main.cpp src/cli.cpp src/partition.cpp src/mpi_io.cpp src/timing.cpp src/t_exchange.cpp src/shm.cpp \
           $(filter-out src/kernel/smoke.cpp,$(wildcard src/kernel/*.cpp))
HEADERS := $(wildcard src/*.hpp src/kernel/*.hpp)

chain_mpi: $(SOURCES) $(HEADERS) Makefile
	$(CXX) $(CXXFLAGS) $(ARCH) $(SOURCES) $(LDFLAGS) -o $@

.PHONY: clean test test-mpi test-perf test-hybrid test-shm
clean:
	$(RM) chain_mpi

test: chain_mpi
	timeout 30s mpirun -np 2 ./chain_mpi --help
	@status=0; timeout 30s ./chain_mpi --impl mpi --order left || status=$$?; test $$status -eq 1
	python3 tools/test_naive_reference.py

test-perf: chain_mpi
	OPENBLAS_NUM_THREADS=1 python3 -B tools/verify_all_variants.py --large

test-mpi: chain_mpi
	python3 -B tools/verify_mpi_output.py --test-suite

test-hybrid: chain_mpi
	OPENBLAS_NUM_THREADS=1 python3 -B tools/test_hybrid_variants.py

test-shm: chain_mpi
	OPENBLAS_NUM_THREADS=1 python3 -B tools/test_shm_variants.py
