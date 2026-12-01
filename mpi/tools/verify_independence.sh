#!/usr/bin/env bash
set -euo pipefail

full=0
case "${1:-}" in
    '') [[ $# == 0 ]] || exit 2 ;;
    --full) [[ $# == 1 ]] || exit 2; full=1 ;;
    *) printf 'Usage: bash %s [--full]\n' "$0" >&2; exit 2 ;;
esac

script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_dir=$(dirname -- "$script_dir")
for dependency in make mpicxx mpirun python3 timeout; do
    command -v "$dependency" >/dev/null || { echo "Missing dependency: $dependency" >&2; exit 1; }
done
python3 -c 'import numpy' || { echo 'Tests require NumPy.' >&2; exit 1; }

scratch=$(mktemp -d)
cleanup() {
    local status=$?
    if (( status == 0 )); then
        rm -rf -- "$scratch"
    else
        printf 'Verification failed (%s); copy and logs retained at %s\n' "$status" "$scratch" >&2
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
copy="$scratch/mpi"

# Copy regular source files only; do not inherit a checkout or generated artifacts.
python3 - "$project_dir" "$copy" <<'PY'
from pathlib import Path
import shutil
import sys

source, destination = map(Path, sys.argv[1:])
paths = {source / 'Makefile', source / 'src/kernel/PROVENANCE.md',
         source / 'tools/verify_independence.sh'}
for folder in ('src', 'src/kernel'):
    for suffix in ('*.cpp', '*.hpp'):
        paths.update((source / folder).glob(suffix))
paths.update((source / 'tools').glob('*.py'))
for path in sorted(paths):
    if not path.is_file() or path.is_symlink() or any(p.is_symlink() for p in path.parents):
        raise SystemExit(f'Expected a regular source file: {path}')
    output = destination / path.relative_to(source)
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, output)
PY

cd -- "$copy"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
run_check() {
    local name=$1
    shift
    printf 'Running %s\n' "$name"
    timeout -k 5s 600s "$@" 2>&1 | tee "$scratch/$name.log"
}
run_check build make -B ARCH= chain_mpi
run_check test make test
run_check mpi make test-mpi
run_check cross python3 -B tools/verify_three_impls.py
if (( full )); then
    run_check variants python3 -B tools/verify_all_variants.py
    run_check hybrid make test-hybrid
    run_check shm make test-shm
fi
echo 'Independent build and correctness checks passed.'
