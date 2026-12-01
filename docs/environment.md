# Environment and reproducibility

## Historical OpenMP measurement environment

| Component | Recorded configuration |
|---|---|
| CPU | 2 × Intel Xeon Platinum 8358P, nominal 2.60 GHz |
| Topology | 32 physical cores per socket; 64 total; no SMT in the recorded setup |
| NUMA | Two domains, one per socket |
| Memory | Approximately 504 GiB reported usable memory |
| OS | Ubuntu 20.04 LTS |
| Compiler | GCC 9.4.0 |
| Common compiler options | `-O3 -std=c++17 -Wall -Wextra -Wpedantic -fopenmp` |
| native512 | `-march=native -mprefer-vector-width=512` |
| native comparison | `-march=native` |
| Placement | One thread per physical core; close binding for headline results |
| Dynamic teams | Disabled |
| Memory placement | Default first touch for headline results; transparent huge pages disabled |

Headline scaling uses block 192 and static scheduling. The fixed-build serial
kernel comparison uses block 128. The 64-thread launch spans both sockets; smaller
close-bound teams in that scaling experiment occupy one socket up to 32 threads.
Worker placement was checked explicitly. On another machine, choose an allowed
physical-core set and verify it; setting a thread count alone does not establish
equivalent placement. `OMP_DYNAMIC=FALSE`, `OMP_PLACES=cores`, and
`OMP_PROC_BIND=close` are useful starting points, not a substitute for checking the
launcher/cpuset topology. NUMA interleaving is a separate experimental condition.

## Local correctness environment

The release candidate is validated on Linux/WSL2 with GCC 13.3.0, GNU Make 4.3,
Open MPI 4.1.6, Python 3.13.5, and NumPy 2.5.0. These runs check outputs and program
behavior; their times are not the historical performance results above.

The module guides list individual test commands and scope:
[OpenMP](../openmp/README.md#build-and-test) and
[MPI](../mpi/README.md#build-and-tests). MPI tests include timeout guards and small
oversubscribed launches. Local MPI launchers require permission to create sockets
and shared-memory mappings even when no remote host is involved.

The oversubscribed Hybrid check also used Open MPI's
`OMPI_MCA_mpi_yield_when_idle=1`, allowing waiting ranks to yield the CPU. This
setting is confined to local correctness validation.

## Build and runtime requirements

- Both modules require a GCC-compatible C++17 compiler and GNU Make. The code also
  uses compiler extensions such as `unsigned __int128`; it is not an MSVC portability
  claim. OpenMP builds require the compiler's OpenMP runtime.
- MPI additionally requires MPI-3 shared windows, `mpicxx`, and `mpirun`.
  SHM requires `MPI_WIN_UNIFIED`; Open MPI 4.1.6 is the tested implementation.
- OpenMP test tools use the Python standard library. MPI tests also use NumPy,
  Bash, and GNU `timeout`. NumPy/BLAS do not enter solver computation.
- The benchmark driver uses Linux/POSIX resource reporting. MPI PSS reporting uses
  Linux procfs and prints unavailable if that information cannot be read.
- The distributed payload I/O uses native MPI doubles with a little-endian binary
  format; cross-endian heterogeneous execution is outside the validated scope.

`make ARCH=` omits CPU-specific architecture flags. Portable here means that no
local CPU ISA is requested at build time; it does not imply validation on every OS,
compiler, or processor family. The default OpenMP build requests native tuning and
512-bit vector preference. MPI defaults to an empty ARCH; request native explicitly.

Compile native binaries where they will run. An executable built on a newer ISA
can fail on an older CPU. The OpenMP Makefile tracks flag changes; the MPI Makefile
requires `make clean` before changing ARCH or other compiler options.

No cluster account, batch scheduler, private repository, historical data files,
or Git checkout is required to build the solvers or run their documented local
examples. The release contains aggregate historical results and tools for new
measurements, not the original measurement archive.
