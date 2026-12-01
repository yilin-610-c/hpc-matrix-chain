"""Compare two course-format matrices or run the local MPI-IO regression suite."""

import argparse
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np

from corrupt_checksum import corrupt_checksum
from generate_mpi_test import generate
from test_naive_reference import HEADER, checksum, write_inputs, write_matrix


def read_checked(path):
    data = path.read_bytes()
    magic, version, flags, rows, cols, expected = HEADER.unpack_from(data)
    if (magic, version, flags) != (b"DSAA3032", 1, 1) or min(rows, cols) == 0:
        raise ValueError(f"{path}: invalid matrix header")
    payload = data[HEADER.size:]
    if len(payload) != 8 * rows * cols or checksum(payload) != expected:
        raise ValueError(f"{path}: invalid payload length or checksum")
    matrix = np.frombuffer(payload, dtype="<f8").reshape((rows, cols), order="F")
    if not np.isfinite(matrix).all():
        raise ValueError(f"{path}: nonfinite matrix")
    return matrix


def verify(reference, output):
    expected, actual = read_checked(reference), read_checked(output)
    if expected.shape != actual.shape:
        raise ValueError(f"expected shape {expected.shape}, got {actual.shape}")
    error = np.max(np.abs(actual - expected))
    if error > 1e-8:
        raise ValueError(f"max absolute error {error:.8g} exceeds 1e-8")
    print(f"PASS {output.name}, shape {actual.shape}, max absolute error {error:.8g}")


def mpi_run(directory, ranks, order, io, output, *, failure=None, **inputs):
    command = ["timeout", "-k", "5s", "120s", "mpirun", "--oversubscribe", "-np", str(ranks),
               "./chain_mpi", "--impl", "mpi", "--order", order, "--io", io, "--block", "32"]
    for name in "ABC":
        command.extend([f"--{name}", str(inputs.get(name, directory / f"{name}.bin"))])
    command.extend(["--D", str(output)])
    result = subprocess.run(command, text=True, capture_output=True)
    if failure is None:
        if result.returncode != 0:
            raise RuntimeError(f"MPI run returned {result.returncode}: {result.stderr}")
        return result.stdout
    if result.returncode != 1 or result.stderr.count(failure) != 1 or output.exists():
        raise RuntimeError(f"expected one '{failure}' error; exit {result.returncode}: {result.stderr}")
    print(f"PASS {ranks} ranks rejected {failure}")


def test_suite(directory):
    ref = directory / "D_ref.bin"
    for dims, ranks, orders, auto in [
        ((12, 8, 10, 6), 4, ("left", "right"), "right"),
        ((10, 6, 8, 4), 2, ("auto",), "right"),
        ((5, 4, 6, 3), 8, ("left", "right"), "right"),
        ((3, 8, 4, 9), 4, ("auto",), "left"),
    ]:
        generate(directory, *dims)
        for order in orders:
            for io in ("independent", "collective"):
                output = directory / f"D-{ranks}-{order}-{io}.bin"
                output.write_bytes(bytes(4096))  # Exercise truncation of an older, larger D.
                summary = mpi_run(directory, ranks, order, io, output)
                selected = auto if order == "auto" else order
                if f"order={selected}, io={io}" not in summary:
                    raise ValueError(f"unexpected summary: {summary}")
                verify(ref, output)
                if ref.read_bytes() != output.read_bytes():
                    raise ValueError("integer fixture must match the reference byte for byte")

    # Identity operands expose any row/column permutation even when XOR is preserved.
    a = np.arange(70, dtype=float).reshape(10, 7)
    write_inputs(directory, (a, np.eye(7), np.eye(7)))
    write_matrix(ref, a)
    for io in ("independent", "collective"):
        output = directory / f"layout-{io}.bin"
        mpi_run(directory, 4, "left", io, output)
        verify(ref, output)

    # Equal FLOP counts, but rounding distinguishes the actual parenthesization.
    a = np.array([[2.0**53, 1.0]])
    b = np.array([[1.0, 1.0], [0.0, 1.0]])
    c = np.array([[1.0], [-1.0]])
    write_inputs(directory, (a, b, c))
    for order in ("left", "right", "auto"):
        output = directory / f"tie-{order}.bin"
        write_matrix(ref, (a @ b) @ c if order == "left" else a @ (b @ c))
        mpi_run(directory, 2, order, "collective", output)
        verify(ref, output)

    generate(directory, 12, 8, 10, 6)
    absent = directory / "absent.bin"
    for name in "ABC":
        damaged = directory / f"bad-{name}.bin"
        corrupt_checksum(directory / f"{name}.bin", damaged)
        mpi_run(directory, 4, "left", "independent", absent, failure="checksum mismatch", **{name: damaged})
    mpi_run(directory, 4, "right", "collective", absent, failure="cannot open MPI file", A=directory / "missing")
    mpi_run(directory, 4, "left", "collective", absent, failure="incompatible chain dimensions", B=directory / "A.bin")
    mpi_run(directory, 4, "left", "collective", directory / "missing" / "out", failure="cannot open MPI file")
    a = read_checked(directory / "A.bin").copy()
    a[-1, 0] = np.inf  # Only the final rank reads this element. The checksum is valid.
    write_matrix(directory / "A.bin", a)
    mpi_run(directory, 4, "left", "collective", absent, failure="nonfinite matrix input")
    (directory / "A.bin").write_bytes(HEADER.pack(b"DSAA3032", 1, 1, 2**31, 2, 0))
    mpi_run(directory, 4, "left", "independent", absent, failure="MPI count/offset limit exceeded")
    write_inputs(directory, (np.ones((46341, 1)), np.ones((1, 1)), np.ones((1, 46341))))
    mpi_run(directory, 2, "right", "collective", absent, failure="output or intermediate exceeds MPI count")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("matrices", nargs="*", type=Path, metavar="FILE")
    parser.add_argument("--test-suite", action="store_true")
    args = parser.parse_args()
    try:
        if args.test_suite and not args.matrices:
            with tempfile.TemporaryDirectory() as tmp:
                test_suite(Path(tmp))
        elif not args.test_suite and len(args.matrices) == 2:
            verify(*args.matrices)
        else:
            parser.error("pass REFERENCE OUTPUT or --test-suite")
    except (OSError, struct.error, ValueError, RuntimeError) as exc:
        raise SystemExit(f"FAIL {exc}")
