"""Generate reproducible course-format matrices and a NumPy reference."""

import argparse
from pathlib import Path

import numpy as np

from test_naive_reference import write_inputs, write_matrix


def generate(directory, m, k, n, p):
    if min(m, k, n, p) < 1:
        raise ValueError("all dimensions must be positive")
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3032)
    # Small signed integers give an exact oracle for either multiplication order.
    a, b, c = (rng.integers(-8, 9, size=shape).astype(float) for shape in [(m, k), (k, n), (n, p)])
    write_inputs(directory, (a, b, c))
    write_matrix(directory / "D_ref.bin", (a @ b) @ c)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--large", "--perf", action="store_true", help="1536x1024x768x512 correctness smoke fixture")
    for flag, default in [("m", None), ("k", None), ("n", None), ("p", None)]:
        parser.add_argument(f"--{flag}", type=int, default=default)
    args = parser.parse_args()
    defaults = (1536, 1024, 768, 512) if args.large else (10, 6, 8, 4)
    dims = [getattr(args, key) if getattr(args, key) is not None else default
            for key, default in zip("mknp", defaults)]
    generate(args.directory, *dims)
