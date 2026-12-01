# MPI matrix chains

Three execution modes compute `D = A × B × C`: Pure MPI, MPI + OpenMP, and MPI
shared-memory windows. Each uses the bundled packed GEMM; this directory builds
independently of `openmp/`. See [kernel provenance](src/kernel/PROVENANCE.md).

## Build and tests

Run commands from this directory. Requirements: Linux, GNU Make, a C++17 MPI compiler
wrapper (`mpicxx`) with OpenMP, and `mpirun`. Tests also need Python 3.8+, NumPy,
Bash, and GNU `timeout`. Open MPI 4.1.6 is the locally validated MPI implementation.

```sh
make ARCH=
make test
make test-mpi
OPENBLAS_NUM_THREADS=1 python3 -B tools/verify_three_impls.py
make test-hybrid
make test-shm
```

`make test` includes CLI and single-rank reference checks. `test-mpi` exercises
MPI-IO, irregular partitions, zero-row ranks, and coordinated input errors.
The Hybrid suite uses tiny matrices with up to 64 ranks or 64 threads; it permits
local oversubscription to check team sizes, not to measure speed. The SHM suite
checks window publication, copy/direct layouts, virtual domains, and error paths.
Cross-verification compares the three implementations with same-order independent
references and checks timing accounting.

Additional small G1/G2 and X1/X2 combinations:

```sh
OPENBLAS_NUM_THREADS=1 python3 -B tools/verify_all_variants.py
```

`make test-perf` is a larger **correctness** smoke, with no speed threshold.
MPI tests have timeouts; a timeout is a failure. `tools/verify_independence.sh`
copies an explicit source allowlist to a temporary directory and builds/tests it;
`--full` adds variants, Hybrid, SHM, and cross-implementation checks.

The default `ARCH` is empty. This Makefile does not track changes to compiler flags:
**clean before switching build configurations**, for example:

```sh
make clean
make ARCH=-march=native
```

Compile native binaries on the execution machine. NumPy is confined to test tools.

## Small example

Build first, then generate exact small-integer fixtures and verify all three modes
using Right association. The shell block is self-contained and uses temporary data.

```sh
example_dir=$(mktemp -d)
OPENBLAS_NUM_THREADS=1 python3 tools/generate_mpi_test.py "$example_dir" \
  --m 10 --k 7 --n 9 --p 5
for impl in mpi hybrid shm; do
  OMP_DYNAMIC=FALSE OMP_PROC_BIND=FALSE OMP_WAIT_POLICY=PASSIVE \
    timeout -k 5s 120s mpirun --oversubscribe --bind-to none -np 4 ./chain_mpi \
    --impl "$impl" --order right --io collective --replicated-io parallel \
    --t-exchange x2 --shm-t-write direct --block 8 --threads 2 --schedule static \
    --A "$example_dir/A.bin" --B "$example_dir/B.bin" --C "$example_dir/C.bin" \
    --D "$example_dir/D-$impl.bin"
  python3 tools/verify_mpi_output.py "$example_dir/D_ref.bin" "$example_dir/D-$impl.bin"
done
```

The launcher flags above are Open MPI options for local correctness testing.
Oversubscription and disabled binding are unsuitable for controlled performance
comparisons. With random floating-point data, use an oracle with the same association.
The command-line verifier checks the file format, checksum, finite values, and
maximum absolute error at most `1e-8`.

## Execution modes and options

`--impl`, `--order`, `--io`, `--A/--B/--C/--D`, and positive `--block` are required.
All ranks must agree on their configuration, including parsed options that do not
affect the selected execution mode.

| Option | Actual applicability |
|---|---|
| `--impl mpi` | Serial packed GEMM within each rank; a single rank uses ordinary file I/O as a reference path |
| `--impl hybrid` | OpenMP packed GEMM within each rank, including a one-rank launch; MPI calls remain on the main thread under `MPI_THREAD_FUNNELED` |
| `--impl shm` | Serial packed GEMM per rank with node-shared operands and Right intermediate storage |
| `--order left\|right\|auto` | Association; auto minimizes arithmetic, choosing right on a tie |
| `--io independent\|collective` | Reading local A rows and, for Right, local B rows; D always uses collective output |
| `--replicated-io root\|parallel` | Pure/Hybrid only: root read + broadcast (G1), or collective column-slice reads + Allgatherv (G2); default root |
| `--t-exchange x1\|x2` | Pure/Hybrid Right only: contiguous gather + repack, or derived-datatype placement; default x1 |
| `--threads N` | Actual threads per Hybrid rank, default 1; Pure/SHM remain serial within a rank |
| `--schedule KIND[,CHUNK]` | Hybrid static/dynamic/guided scheduling, default static; Hybrid uses automatic Split-K |
| `--shm-t-write copy\|direct` | SHM Right only: private local T then copy, or GEMM directly into shared T; default copy |
| `--virtual-nodes N` | SHM test-only subdivision of each real shared-memory domain; default 1 |

G2 always reads column slices collectively, independent of `--io`. SHM instead has
one leader per shared domain read its full replicated operands. Its actual CONFIG
output reports `node-root` and, for Right, `leaders-bcast`; the Pure/Hybrid G1/G2
and X1/X2 switches do not select SHM strategies. Left has no shared T exchange, so
copy/direct does not change its computation.

## Data layout and synchronization

A and D have balanced row ownership. Right additionally partitions B's rows and
assembles `T = BC`. Non-divisible dimensions and zero-row ranks are supported;
empty ranks still participate in collective operations.

SHM shares B/C for Left and C/T for Right. Windows require `MPI_WIN_UNIFIED`.
Writers publish with `MPI_Win_sync`, a node barrier, and another sync; Right T is
published before and after leader exchange. Direct writes retain this protocol.
The inter-domain path uses explicit rank-to-leader ownership and broadcasts row
blocks through derived datatypes, without assuming contiguous rank placement.

Virtual domains exercise that exchange path on one physical machine. **Virtual-node
tests do not establish correctness or performance on physical multi-node systems.**

## Timing and limits

Rank 0 prints per-phase Min/Mean/Max in seconds. Leaf phases include operand I/O,
replication communication, `gemm1/2`, `t_comm`, `t_repack`, `t_setup`, allocation,
checksums, and synchronization. `compute`, `t_exchange`, and `e2e` are overlapping
aggregates: do not add them again to leaf times. Independent phase maxima can
belong to different ranks and cannot be summed into an end-to-end time.

`e2e` excludes launcher startup, the initial world barrier, PSS collection, printed
summaries, and external verification. The single-rank Pure reference includes
ordinary reader/writer allocation and validation within I/O; its detailed phases
are not interchangeable with distributed-path phases. PSS is an optional Linux
snapshot after output, summed per physical node while buffers remain live, not peak
memory. Shared payload bytes are a separate allocation measure.

MPI matrices are constrained by `int` element counts and address/file-offset limits;
oversized inputs are rejected rather than transferred in large-count chunks.
Coordinated checkpoints handle tested input/configuration errors, not arbitrary
rank crashes or recovery from every MPI failure. Actual thread/rank binding is a
launcher and environment responsibility.
