"""End-to-end checks against small exact-integer products, without NumPy."""

from pathlib import Path
import random
import subprocess
import sys
import tempfile

from test_matrix_io import encode


def multiply(x, y):
    # Python integers are exact; independent row-list representation.
    return [[sum(a * b for a, b in zip(row, col)) for col in zip(*y)] for row in x]


def encoded(matrix):
    rows, cols = len(matrix), len(matrix[0])
    return encode(rows, cols, [matrix[i][j] for j in range(cols) for i in range(rows)])


def main():
    binary = Path(sys.argv[1] if len(sys.argv) > 1 else "build/chain_demo").resolve()
    rng = random.Random(3032)
    shapes = [(1, 1, 1, 1), (2, 3, 2, 1), (7, 5, 9, 3), (1, 7, 2, 9),
              (9, 2, 7, 1), (3, 3, 3, 3)]
    shapes += [tuple(rng.randint(1, 9) for _ in range(4)) for _ in range(12)]
    checks = 0
    with tempfile.TemporaryDirectory(prefix="chain_reference_") as folder:
        root = Path(folder)
        paths = [root / f"{name}.dsaa3032mat" for name in "ABCD"]
        for m, k, n, p in shapes:
            matrices = [[[rng.randint(-3, 3) for _ in range(cols)] for _ in range(rows)]
                        for rows, cols in [(m, k), (k, n), (n, p)]]
            for path, matrix in zip(paths, matrices):
                path.write_bytes(encoded(matrix))
            a, b, c = matrices
            expected = encoded(multiply(multiply(a, b), c))
            left = 2 * m * k * n + 2 * m * n * p
            right = 2 * k * n * p + 2 * m * k * p
            for assoc in ["left", "right", "auto"]:
                for block in [None, 1, 2, 4, 16]:
                    options = [] if block is None else ["--block", str(block)]
                    result = subprocess.run([str(binary), assoc, *options, *map(str, paths)],
                                            capture_output=True, text=True)
                    assert result.returncode == 0, result.stderr
                    selected = assoc if assoc != "auto" else ("left" if left < right else "right")
                    assert f"selected={selected}" in result.stdout, result.stdout
                    assert paths[3].read_bytes() == expected, (m, k, n, p, assoc, block)
                    if block is not None:
                        assert "VERIFY_OK r=" in result.stdout, result.stdout
                    checks += 1
        paths[1].write_bytes(encode(1, 1, [1]))
        paths[0].write_bytes(encode(2, 3, [1] * 6))
        result = subprocess.run([str(binary), "auto", *map(str, paths)],
                                capture_output=True, text=True)
        assert result.returncode != 0 and "incompatible chain" in result.stderr
        checks += 1
        for block in ["0", "-1", "2x", "", "999999999999999999999999999"]:
            result = subprocess.run([str(binary), "auto", "--block", block],
                                    capture_output=True, text=True)
            assert result.returncode != 0 and "positive integer" in result.stderr
            checks += 1
        result = subprocess.run([str(binary), "auto", "--block"], capture_output=True, text=True)
        assert result.returncode != 0 and "missing block size" in result.stderr
        checks += 1
        # Public file input rejects nonfinite values before starting either GEMM.
        paths[0].write_bytes(encode(1, 1, [float("inf")]))
        paths[1].write_bytes(encode(1, 1, [1]))
        paths[2].write_bytes(encode(1, 1, [1]))
        paths[3].unlink()
        result = subprocess.run([str(binary), "auto", "--block", "2", *map(str, paths)],
                                capture_output=True, text=True)
        assert result.returncode == 1 and "nonfinite matrix input" in result.stderr
        assert not paths[3].exists(), "invalid input must not publish output"
        checks += 1
    print(f"PASS: {checks} end-to-end chain checks with exact-integer oracle")


if __name__ == "__main__":
    main()
