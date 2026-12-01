# hpc-matrix-chain

An experimental C++17 implementation of double-precision matrix-chain multiplication,
`D = A × B × C`. It explores four layers of performance: choosing the arithmetic
order, improving memory locality and SIMD execution, distributing work across
threads, and coordinating computation and data movement across MPI ranks.

## Performance highlights

Historical OpenMP measurements on **three 1536 × 1536 matrices**, using a dual-socket
**Intel Xeon Platinum 8358P with 64 physical cores**:

| Comparison | Result |
|---|---:|
| Packed kernel, 64 OpenMP threads, block 192 | **1.71 TFLOP/s** |
| Same configuration versus serial packed, block 192 | **37.8× speedup** |
| Serial packed versus contiguous, both native512 and block 128 | **3.04× speedup** |

Each figure uses the median of seven measurements. Each speedup has its own matched
baseline from the same experiment job; **the two speedups must not be multiplied**.
Chain timing excludes file I/O and numerical verification. The 64-thread headline
configuration did not trigger Split-K. See [performance](docs/performance.md) for
times, methodology, and the cases where an optimization increased execution time.

## Implementations

- **[OpenMP](openmp/README.md):** naive and blocked serial baselines, loop interchange,
  panel packing, an AVX-512 register microkernel with alternative SIMD paths,
  output-tile scheduling, adaptive Split-K, and reusable thread-local packing buffers.
- **[MPI](mpi/README.md):** Pure MPI, MPI + OpenMP, and MPI shared-memory windows;
  balanced row decomposition, MPI-IO, replicated operands, two intermediate exchange
  layouts, shared-intermediate copy/direct writes, and separate timing of computation,
  communication, and I/O. The module includes local numerical cross-verification.

The numerical kernels are self-written; BLAS libraries are not used by the solvers.
NumPy is used only by MPI test tools as an independent reference.

## Quick start

From the repository root, on Linux with GCC/OpenMP, GNU Make, and Python:

```sh
make -C openmp ARCH= chain_omp
make -C openmp ARCH= test
```

With an MPI development installation and NumPy:

```sh
make -C mpi ARCH=
make -C mpi test
make -C mpi test-mpi
```

Follow the [OpenMP example](openmp/README.md#small-example) or the
[MPI example](mpi/README.md#small-example) to generate inputs and compare outputs.
Both modules build independently. `ARCH=` selects a portable build;
[environment notes](docs/environment.md) explain native builds and dependencies.

[Architecture and source map](docs/architecture.md) ·
[OpenMP performance](docs/performance.md) ·
[Environment](docs/environment.md)
