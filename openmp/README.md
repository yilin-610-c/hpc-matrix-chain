# Serial and OpenMP matrix chains

Compute `D = A × B × C` using self-written double-precision GEMMs. Commands below
run from this directory. Requirements: Linux, GNU Make, a GCC-compatible C++17
compiler with OpenMP, and Python 3.8+ (standard library only).

## Build and test

```sh
make ARCH= chain_omp
make ARCH= test
```

`ARCH=` omits CPU-specific flags. The default `make` uses
`-march=native -mprefer-vector-width=512`; compile native binaries on the machine
that will execute them. Changing compiler flags triggers a rebuild automatically.
`make ARCH= test-full` and `make ARCH= test-sanitize` provide additional correctness
and sanitizer checks. Tests named `v2` remain part of the current regression suite.
Default tests generate their own fixtures. The optional legacy course-archive test
requires an externally supplied archive and is not part of these instructions.

## Small example

This example exercises remainder tiles and compares both packed implementations
with a naive, same-order reference. Keep generated inputs separate from outputs.

```sh
example_dir=$(mktemp -d)
python3 tools/generate_inputs.py --output-dir "$example_dir/inputs" \
  --m 17 --k 13 --n 11 --p 7 --seed 1
for impl in naive serial omp; do
  case "$impl" in
    naive) set -- ;;
    serial) set -- --kernel packed --block 8 ;;
    omp) set -- --kernel packed --block 8 --threads 2 --schedule static ;;
  esac
  ./chain_omp --A "$example_dir/inputs/A.dsaa3032mat" \
    --B "$example_dir/inputs/B.dsaa3032mat" --C "$example_dir/inputs/C.dsaa3032mat" \
    --D "$example_dir/$impl.bin" --impl "$impl" --assoc right "$@"
done
python3 tools/verify_output.py "$example_dir/serial.bin" "$example_dir/naive.bin"
python3 tools/verify_output.py "$example_dir/omp.bin" "$example_dir/naive.bin"
```

## Options and output

| Option | Meaning |
|---|---|
| `--A`, `--B`, `--C`, `--D` | Input files and output file |
| `--impl naive\|serial\|omp` | Execution mode; default `omp` |
| `--kernel original\|contiguous\|packed` | Blocked kernel; default `packed` |
| `--block N` | Required positive tile width for blocked modes |
| `--assoc left\|right\|auto` | `(AB)C`, `A(BC)`, or the lower FLOP count; default `auto`, right on ties |
| `--threads N` | Required positive OpenMP team size |
| `--schedule KIND[,CHUNK]` | `static`, `dynamic`, or `guided`; default `static` |
| `--split auto\|off` | OpenMP Split-K policy; default `auto` |
| `--repeat N` | Report the median chain time of N computations |
| `--verify none\|naive` | Optional same-order reference after timing |

`ASSOC`, `OPENMP`, and `SPLIT` report the selected order, actual teams, scheduling,
and split parts. `TIME` is the chain median; `STAGES` reports each product.
Separate stage medians need not add up to the chain median.

The binary format has a 40-byte header, column-major little-endian binary64 values,
and an XOR checksum. The existing format magic and filename extension are retained
for compatibility. Invalid headers, lengths, checksums, and non-finite inputs are
rejected. The external verifier requires a relative Frobenius residual below `1e-8`.
Compare floating-point outputs using the same association.

## Local benchmark driver

The driver calls the same chain implementation as the solver, generates an
independent reference outside timing, and emits JSON lines with warmup/measurement
phases, stage times, checksums, residuals, and actual team sizes. Using the inputs
from the small example:

```sh
make ARCH= build/bench_chain
./build/bench_chain \
  --A "$example_dir/inputs/A.dsaa3032mat" \
  --B "$example_dir/inputs/B.dsaa3032mat" \
  --C "$example_dir/inputs/C.dsaa3032mat" \
  --impl omp --kernel packed --assoc right --block 8 \
  --threads 2 --schedule static --split auto \
  --warmups 1 --repeats 2 --batch 1 --memory-only 0 --reference naive/original
```

This tiny run verifies the measurement workflow; it is not a performance experiment.
Use larger inputs, an appropriate native build, controlled placement, warmups, and
interleaved configurations for meaningful comparisons. Large naive references are
expensive; the driver also supports `serial/original` and `serial/contiguous` with
`--reference-block N`, or a matching precomputed `--reference-file`.

Historical measurements and their timing boundaries are described in
[performance](../docs/performance.md). This driver needs no cluster account,
private checkout, historical measurements, or Git history.
