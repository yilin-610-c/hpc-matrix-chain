# OpenMP performance

These are selected aggregate results from historical measurements of the serial
and OpenMP implementation. Raw measurements and original run logs are not distributed
in this repository, so the aggregates cannot be independently recomputed from
public per-sample data. The included [benchmark driver](../openmp/README.md#local-benchmark-driver)
supports new measurements without access to those records.

## Workload and environment

For the headline comparisons, A, B, and C are each **1536 × 1536**, binary64,
column-major matrices. Auto chooses Right association, `A(BC)`, on the arithmetic
tie. The two products perform `4 × 1536³ = 14,495,514,624` FLOPs.

The host was a dual-socket Intel Xeon Platinum 8358P, with 32 physical cores per
socket, no SMT in the recorded configuration, and one NUMA domain per socket.
Measurements used GCC 9.4.0 on Ubuntu 20.04. `native512` denotes
`-O3 -std=c++17 -fopenmp -march=native -mprefer-vector-width=512`.
See [environment](environment.md) for placement and build details.

## Core comparisons

| Comparison set | Implementation | Block | Threads | Build | Median time |
|---|---|---:|---:|---|---:|
| Full-node scaling | Serial packed | 192 | 1 | native512 | 319.801297 ms |
| Full-node scaling | OpenMP packed | 192 | 64 | native512 | 8.455518 ms |
| Fixed-build kernels | Serial contiguous | 128 | 1 | native512 | 1198.139942 ms |
| Fixed-build kernels | Serial packed | 128 | 1 | native512 | 394.278961 ms |

Each entry is the median of **seven measurements**. Each pair was interleaved
within its own experiment job, using the same shape, association, build, and block.
The two comparison sets are separate; their baselines are not interchangeable.

- **Throughput:** `14,495,514,624 / 0.008455518` = **1.7143 TFLOP/s**.
- **Parallel speedup:** `319.801297 / 8.455518` = **37.8216×** over serial packed;
  this corresponds to 59.10% parallel efficiency at 64 threads.
- **Fixed-build kernel speedup:** `1198.139942 / 394.278961` = **3.0388×**.

The 64-thread time has an IQR of **8.365497–8.562518 ms**. It uses static scheduling,
close binding, default first-touch placement, and automatic split selection, which
chooses **one part for both products**. Split-K does not explain this headline.

Do not multiply the two speedups: they use different blocks and comparison sets.
Nor is 37.8× relative to a naive loop or a one-thread OpenMP run.

The 3.04× result controls the compiler configuration. If each kernel instead uses
its faster measured build at block 128, contiguous uses `native` (970.444176 ms)
and packed uses `native512` (394.278961 ms), giving approximately **2.46×**.
That is a different, explicitly tuned comparison.

## Measurement boundaries and repetition

Chain time includes intermediate/output allocation, both GEMMs, and their required
synchronization. It excludes file I/O, reference construction, numerical validation,
and OpenMP thread-pool creation. Thus it is neither pure microkernel time nor an
end-to-end application time including input loading.

For each non-naive sample, a fresh process performs two warmups and one measured
computation. Configurations are interleaved in shuffled rounds with seed 3032;
headline comparisons have seven measured samples per configuration. Every output
is checked outside timing against a separately computed same-order reference.
Reported throughput divides the selected association's FLOPs by the median time.
Stage times are reduced separately and need not sum to the chain median.

## Adaptive Split-K

With too few output tiles, splitting the reduction dimension exposes more work.
The following comparisons use packed kernels, block 128, **8 threads**, native512,
static scheduling, auto association, and five samples per configuration. Each
off/auto pair is from the same experiment job.

| Dimensions `(m,k,n,p)` | Off median | Auto median | Off / auto | Auto parts, first / second |
|---|---:|---:|---:|---:|
| `(1792,96,1152,72)` | 1.169181 ms | 0.788408 ms | 1.483× | 5 / 1 |
| `(72,1152,96,1792)` | 0.909763 ms | 0.517376 ms | 1.758× | 5 / 1 |
| `(40,1408,1408,40)` | 1.957934 ms | 1.325702 ms | 1.477× | 2 / 6 |
| `(801,517,673,389)` | 4.806371 ms | 4.475326 ms | 1.074× | 2 / 1 |

There is also a negative result. For three **1024 × 1024** matrices at block 192,
**64 threads**, static scheduling, native512, close/default placement, and seven
samples, automatic splitting takes **5.722460 ms** versus **4.895667 ms** with
splitting off: **16.9% longer**. Auto selects three parts per product and has a wide
IQR of **5.650202–14.983638 ms**; off has an IQR of **4.861703–4.963311 ms**.

The planner estimates utilization, but extra partial storage, initialization, and
reduction can cost more than the parallelism saves. Its thresholds were retained;
the negative result is not hidden by a special case for this workload.

## Interpretation and limits

Packing and register blocking reduce output traffic, but also have setup costs.
Larger cache blocks can improve reuse while leaving fewer tiles to schedule.
Wider vectors do not guarantee better runtime: the contiguous kernel is slower
under native512 than native in the matched serial example above. Hardware counters
and actual AVX frequency were not measured, so frequency and load/store effects
remain possible explanations rather than established causes.

The results describe specific shapes, a compiler, and a CPU topology. Short chains
are sensitive to allocation, page faults, scheduling, and synchronization. Local
correctness runs, virtualized execution, and oversubscribed MPI tests are not used
as evidence for these performance claims. The historical numbers are not a promise
that a portable build or another machine will reproduce the same throughput.
