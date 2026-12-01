# Rank-local GEMM provenance

The ten files below originate from the same project's serial/OpenMP implementation,
now included in [openmp/src](../../../openmp/src). The original kernel snapshot was
commit `510fb99e6fc0043104cbe721090849bcd952ce4a`; these adaptations were first
made on 2026-11-25. The blob identifiers record the source contents before adaptation
and comment translation. They are provenance identifiers, not a requirement to
retrieve private history. Compare the linked source counterparts in this repository.

The MPI module builds entirely from its own files. Computation and optimization
policies are retained from the selected implementation; release edits to C++ are
limited to comment translation and the MPI CLI help description.

| Included source counterpart | P2 file | Original blob ID | Purpose and local changes |
|---|---|---|---|
| [`openmp/src/gemm.cpp`](../../../openmp/src/gemm.cpp) | `gemm.cpp` | `4a3e1993d37968137e3186e11298b861984a6d8e` | Naive oracle, serial packed driver and owning-matrix validation. Kept both computation bodies as private nonempty functions behind zero-dimension wrappers. Omitted kernel selection, owning-matrix multiply helpers, unrelated variants and their tile include. |
| [`openmp/src/gemm.hpp`](../../../openmp/src/gemm.hpp) | `gemm.hpp` | `266198b1800480741bc34ab13802b895580108e2` | Public GEMM interface. Retained the two serial signatures and matrix validation, updated the shape contract and matrix include, included parallel declarations for OpenMP builds, and added a macro guard. The upstream kernel enum lives in the parallel source. |
| [`openmp/src/packed_kernel.hpp`](../../../openmp/src/packed_kernel.hpp) | `packed_kernel.hpp` | `277d0dbf45c5f05a18651e00ef061e0dce6b1867` | Aligned thread-local buffers, panel packing, SIMD microkernel and clipped tiles. Replaced `#pragma once` with a macro guard. |
| [`openmp/src/kernel_tiles.hpp`](../../../openmp/src/kernel_tiles.hpp) | `kernel_tiles.hpp` | `f4445b3a71005cd001845526ef8def15ada7077f` | Original and contiguous tile updates referenced by the shared P1 parallel template. Replaced `#pragma once` with a macro guard. |
| [`openmp/src/parallel.cpp`](../../../openmp/src/parallel.cpp) | `parallel.cpp` | `0e1c563ae8c588e6b6dc76dfc7479d30cb6186c4` | OpenMP scheduling, automatic split planning, tile execution and reduction. Compiled under `_OPENMP`, moved the kernel enum here, and added an empty return in the packed wrapper. Omitted warm-up, other drivers, owning-matrix wrappers and the forced-split test entry. The parallel computation template is unchanged. |
| [`openmp/src/parallel.hpp`](../../../openmp/src/parallel.hpp) | `parallel.hpp` | `c799760d9cc71d45322ae6b500b7574280039c9e` | Schedule and split types, configuration helpers and packed entry point. Kept the declarations used by the P2 interface, replaced the matrix include with `<cstddef>`, documented empty returns, and added macro and OpenMP guards. |
| [`openmp/src/matrix.cpp`](../../../openmp/src/matrix.cpp) | `matrix_io.cpp` | `933b9a8e0071c105f6d707795bf3632c9a3ebcab` | Matrix construction, file read/write, header and payload encoding/decoding, length and checksum checks. Renamed the file and its local header include. |
| [`openmp/src/matrix.hpp`](../../../openmp/src/matrix.hpp) | `matrix_io.hpp` | `f9884c25e4a4a64616bd65146acea2dc511b6948` | Owning column-major matrix, aligned allocator, I/O and checksum declarations. Renamed the header and replaced `#pragma once` with a macro guard. |
| [`openmp/src/verify.cpp`](../../../openmp/src/verify.cpp) | `verify.cpp` | `725737eb7f990f650f93e30eb710fae442fd3df9` | Relative Frobenius residual and formatted verification result. No modifications. |
| [`openmp/src/verify.hpp`](../../../openmp/src/verify.hpp) | `verify.hpp` | `d915da5e525c5ab530c6328a5dda3675bf9b6329` | Verification API, tolerance and safe denominator. Updated the matrix include and replaced `#pragma once` with a macro guard. |

`smoke.cpp` is test code written for the MPI module. It defines a main function only with
`-DTEST_MAIN`.

## Calling the kernels from an MPI rank

Include `gemm.hpp`. Supply local dimensions in **M, K, N** order. For nonempty
products, X is M×K, Y is K×N, and Z is M×N. The three strides are in doubles
and must be at least M, K and M respectively. Z must occupy separate storage
from X and Y. Each call overwrites the logical output and preserves padding.
When combining products from multiple MPI panels, accumulate their outputs separately.

```cpp
chain::gemm_naive(x, y, z, m, k, n, ldx, ldy, ldz);
chain::gemm_blocked_packed(x, y, z, m, k, n, ldx, ldy, ldz, block);

#ifdef _OPENMP
chain::ParallelConfig config{threads, chain::parse_schedule("guided,2"),
                             chain::SplitMode::automatic};
std::size_t parts;
int team = chain::gemm_parallel_packed(x, y, z, m, k, n, ldx, ldy, ldz,
                                       block, config, &parts);
#endif
```

Use a positive block size and thread count. Schedules accept `static`, `dynamic`
or `guided` with an optional positive chunk. `SplitMode::off` forces one K part.
The parallel function returns the actual team size and optionally reports the
number of K parts. If any dimension is zero, all three calls return before
validation or buffer access, so null pointers are valid. Z retains its previous
contents even for K=0. The parallel wrapper reports zero threads and zero parts.

For whole matrix files use `chain::read_matrix` and `chain::write_matrix` from
`matrix_io.hpp`. They decode and encode the 40-byte little-endian DSAA3032
header and column-major binary64 payload. Owning matrices and on-disk shapes
require positive dimensions. Empty rank-local slices use the raw GEMM interfaces.
For small tests, `chain::verify_result` from `verify.hpp` compares two owning
matrices using the inherited tolerance of 1e-8.

## Standalone smoke test

Run from `mpi/` with a C++17 MPI compiler wrapper.

```sh
mpicxx -std=c++17 -O3 -fopenmp -Isrc/kernel src/kernel/*.cpp -o test_kernel_smoke -DTEST_MAIN
./test_kernel_smoke
mpicxx -std=c++17 -O3 -fopenmp-simd -Isrc/kernel src/kernel/*.cpp -o test_kernel_simd -DTEST_MAIN
./test_kernel_simd
```

Use at least `-fopenmp-simd` in serial builds so the compiler honors P1's
`omp simd` directives. Use `-fopenmp` for the threaded entry point. The compiler's
target ISA selects 16×6 (AVX-512F), 8×6 (AVX2), or 4×4 (fallback).
