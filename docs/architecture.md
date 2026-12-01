# Architecture and implementation map

For `A: m×k`, `B: k×n`, and `C: n×p`, both modules compute the same matrix chain
with self-written double-precision kernels. They retain separate build boundaries:
the MPI module carries its own adapted kernel sources and needs no sibling module.

## Association changes both work and storage

Left association `(AB)C` performs `2mkn + 2mnp` FLOPs and forms an `m×n`
intermediate. Right association `A(BC)` performs `2knp + 2mkp` FLOPs and forms a
`k×p` intermediate. Auto chooses the smaller arithmetic count, with right on ties,
using overflow-safe comparisons. This is an arithmetic policy: communication,
memory placement, and parallel utilization are not part of its cost function.

## Locality, packing, and SIMD

Matrices are column-major. The original blocked kernel uses a j/i/q traversal;
the contiguous version interchanges the inner loops to j/q/i, enabling consecutive
row accesses and vectorized updates. Cache blocking bounds the active region, but
the contiguous loop still loads and stores output vectors repeatedly.

The packed kernel copies panels into layouts used by a register-blocked microkernel.
Each loaded vector contributes to several output columns while partial sums stay
in registers. Compile-time ISA selection provides 16×6 tiles for AVX-512, 8×6 for
AVX2, and a 4×4 fallback. Packing handles clipped edges and non-divisible dimensions.
Aligned thread-local packing buffers grow as needed and are reused across calls,
avoiding repeated buffer allocation. Matrix/output allocation remains separate.

## OpenMP ownership and Split-K

Ordinary OpenMP execution gives one thread ownership of each output tile. A thread
initializes its tile once and accumulates over reduction panels. Static, dynamic,
and guided schedules control assignment; the first product's barrier makes its
complete intermediate available before the second product begins.

Too few output tiles leave threads idle. Adaptive Split-K divides the reduction
dimension so that multiple work units can contribute to a tile. Each owns a private
partial output; after synchronization, a fixed-order reduction combines them.
The planner targets estimated utilization of 0.85, limits parts by panel count and
four times the team size, and caps partial storage at 256 MiB. When at least half
as many tiles as threads exist, it requires at least two panels per split part.

Splitting changes floating-point reduction order and adds storage, initialization,
and merge costs. It can improve utilization without improving runtime. The
[performance examples](performance.md#adaptive-split-k) include both outcomes.
Tests require deterministic outputs across schedules for a fixed partition;
unsplit runs also check agreement across thread counts.

## MPI decomposition and operand movement

Ranks receive contiguous, balanced row ranges: the first remainder ranks own one
extra row. Zero-row ranks still follow the same collective sequence.

```text
Left:   A_r × B -> T_r       T_r × C -> D_r
        local   replicated  local   replicated

Right:  B_r × C -> T_r -> assemble T -> A_r × T -> D_r
        local   replicated             local replicated/shared
```

Pure MPI calls serial packed GEMM. Hybrid calls the OpenMP packed implementation
with the requested threads and schedule; only the main thread makes MPI calls,
under `MPI_THREAD_FUNNELED`.

MPI-IO file views map rank-owned rows from column-major files into packed local
storage. Independent and collective reads are selectable for distributed A and B.
D uses collective writes. Replicated operands in Pure/Hybrid use either root
reading followed by broadcast (G1), or parallel column reads and Allgatherv (G2).

Right requires the assembled intermediate for the second multiplication:

- **X1:** gather each rank's contiguous local payload, then repack the gathered
  blocks into global column-major T. This uses an additional full-size buffer.
- **X2:** use vector/resized datatypes to gather directly into global row positions,
  removing the explicit repacking buffer and pass. MPI may still pack internally.

## Shared-memory windows

SHM forms real node communicators with `MPI_Comm_split_type` and a leader
communicator. A leader allocates each shared matrix; other ranks query its mapping.
The implementation requires the unified window memory model and opens a shared
access epoch. A/C ownership is not replaced wholesale: A, Right B, and D remain
rank-local. Shared operands are B/C for Left and C/T for Right.

Right has two publication paths. Copy computes into private local T then copies
columns into shared storage. Direct passes global T's leading dimension to the
local GEMM and writes the rank's rows in place. Both use explicit publication
sync/barrier/sync steps. Across shared domains, leaders broadcast row blocks using
the recorded ownership map. Direct removes an explicit copy but can expose
different cache-line and NUMA behavior.

## Verification and timing

Correctness tests use generated matrices, independent references, padded strides,
edge tiles, zero-row partitions, malformed inputs, and cross-implementation checks.
Floating-point references use the same association. Numerical checks and reference
construction are excluded from reported computation timing.

The OpenMP driver measures the two-product chain, including intermediate/output
allocation and inter-product synchronization. MPI additionally tracks input/output,
operand replication, intermediate exchange/repacking, allocation, checksums, and
synchronization. Its overlapping aggregates and per-rank reductions are documented
in the [MPI timing notes](../mpi/README.md#timing-and-limits).

## Claim-to-source map

| Implementation feature | Source | Verification |
|---|---|---|
| FLOP-aware association | [OpenMP chain](../openmp/src/chain.cpp), [MPI driver](../mpi/src/main.cpp) | [Chain tests](../openmp/tests/test_chain.py), [MPI suite](../mpi/tools/verify_mpi_output.py) |
| Naive and blocked baselines; loop interchange | [GEMM](../openmp/src/gemm.cpp), [tile kernels](../openmp/src/kernel_tiles.hpp) | [Blocked tests](../openmp/tests/test_blocked.cpp), [kernel tests](../openmp/tests/test_v2_kernels.cpp) |
| Panel packing; AVX-512/AVX2/fallback; reusable thread-local buffers | [Packed kernel](../openmp/src/packed_kernel.hpp) | [Packed tests](../openmp/tests/test_v3_packed.cpp), [alignment tests](../openmp/tests/test_v3_alignment.cpp) |
| Output-tile ownership and scheduling | [Parallel driver](../openmp/src/parallel.cpp) | [Parallel tests](../openmp/tests/test_parallel.cpp), [CLI tests](../openmp/tests/test_release_cli.py) |
| Adaptive Split-K | [Parallel driver](../openmp/src/parallel.cpp) | [Planner](../openmp/tests/test_v3_split_plan.cpp), [split numerics](../openmp/tests/test_v3_split.cpp), [split CLI](../openmp/tests/test_v3_split_cli.py) |
| Pure MPI and Hybrid | [MPI driver](../mpi/src/main.cpp), [local OpenMP kernel](../mpi/src/kernel/parallel.cpp) | [Hybrid suite](../mpi/tools/test_hybrid_variants.py) |
| Balanced/irregular/zero-row decomposition | [Partition](../mpi/src/partition.cpp) | [MPI suite](../mpi/tools/verify_mpi_output.py), [variants](../mpi/tools/verify_all_variants.py) |
| MPI-IO and G1/G2 replicated operands | [MPI I/O](../mpi/src/mpi_io.cpp) | [MPI suite](../mpi/tools/verify_mpi_output.py), [variants](../mpi/tools/verify_all_variants.py) |
| X1/X2 intermediate exchange | [Exchange](../mpi/src/t_exchange.cpp) | [Variants](../mpi/tools/verify_all_variants.py) |
| Shared windows and T copy/direct publication | [SHM](../mpi/src/shm.cpp), [MPI driver](../mpi/src/main.cpp) | [SHM suite](../mpi/tools/test_shm_variants.py) |
| Rank-local GEMM reuse | [Kernel sources and provenance](../mpi/src/kernel/PROVENANCE.md) | [Kernel smoke](../mpi/src/kernel/smoke.cpp), [cross-verification](../mpi/tools/verify_three_impls.py) |
| Computation/communication/I/O accounting | [Timer](../mpi/src/timing.cpp), [MPI driver](../mpi/src/main.cpp) | [Cross-verification](../mpi/tools/verify_three_impls.py), [variants](../mpi/tools/verify_all_variants.py) |

Local tests exercise one physical machine, including virtual shared domains. They
do not establish physical multi-node behavior. Oversized MPI counts are rejected;
this implementation is an experimental solver, not a fault-tolerant runtime.
