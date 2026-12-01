"""Run the reference tests, or use --generate DIR to keep the rectangular fixture."""

import argparse
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np


HEADER = struct.Struct("<8sIIQQQ")


def checksum(payload):
    return int(np.bitwise_xor.reduce(np.frombuffer(payload, dtype="<u8")))


def write_matrix(path, matrix):
    payload = np.asarray(matrix, dtype="<f8").tobytes(order="F")
    path.write_bytes(HEADER.pack(b"DSAA3032", 1, 1, *matrix.shape, checksum(payload)) + payload)


def read_matrix(path):
    data = path.read_bytes()
    magic, version, flags, rows, cols, expected_checksum = HEADER.unpack_from(data)
    payload = data[HEADER.size:]
    assert (magic, version, flags) == (b"DSAA3032", 1, 1)
    assert len(payload) == 8 * rows * cols and checksum(payload) == expected_checksum
    return np.frombuffer(payload, dtype="<f8").reshape((rows, cols), order="F")


def rectangular_matrices(dims):
    rng = np.random.default_rng(3032)
    return [rng.standard_normal((rows, cols)) for rows, cols in zip(dims, dims[1:])]


def write_inputs(directory, matrices):
    for name, matrix in zip("ABC", matrices):
        write_matrix(directory / f"{name}.bin", matrix)


def run(directory, order, ranks=1, **paths):
    command = ["timeout", "30s", "mpirun", "-np", str(ranks), "./chain_mpi",
               "--impl", "mpi", "--io", "independent", "--order", order, "--block", "128"]
    for name in "ABCD":
        command.extend([f"--{name}", str(paths.get(name, directory / f"{name}.bin"))])
    return subprocess.run(command, capture_output=True, text=True)


def check_product(directory, matrices, order, selected):
    a, b, c = matrices
    expected = (a @ b) @ c if selected == "left" else a @ (b @ c)
    output = directory / f"D-{order}.bin"
    result = run(directory, order, D=output)
    assert result.returncode == 0, result.stderr
    assert f"Selected order: {selected} (requested {order})" in result.stdout, result.stdout
    actual = read_matrix(output)
    assert actual.shape == expected.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    max_error = np.max(np.abs(actual - expected))
    print(f"PASS {a.shape} {b.shape} {c.shape}, {order} -> {selected}, max abs error {max_error:.3g}")


def check_failure(directory, message, **options):
    result = run(directory, "left", **options)
    assert result.returncode == 1 and result.stderr.count(message) == 1, result.stderr
    assert not (directory / "D.bin").exists()
    print(f"PASS rejected: {message}")


def test_reference(directory):
    matrices = rectangular_matrices((4, 3, 5, 2))
    write_inputs(directory, matrices)
    for order, selected in [("left", "left"), ("right", "right"), ("auto", "right")]:
        check_product(directory, matrices, order, selected)

    check_failure(directory, "A.cols (3) must equal B.rows (4)", B=directory / "A.bin")
    check_failure(directory, "B.cols (5) must equal C.rows (4)", C=directory / "A.bin")
    check_failure(directory, "cannot open input file", A=directory / "missing.bin")
    check_failure(directory, "cannot open output file", D=directory)
    damaged = bytearray((directory / "C.bin").read_bytes())
    damaged[-1] ^= 1
    (directory / "damaged.bin").write_bytes(damaged)
    check_failure(directory, "checksum mismatch", C=directory / "damaged.bin")

    matrices = rectangular_matrices((2, 5, 3, 4))
    write_inputs(directory, matrices)
    check_product(directory, matrices, "auto", "left")

    # Equal FLOP counts. Rounding 2**53 + 1 makes the left result 0 and the right -1.
    matrices = [np.array([[2.0**53, 1.0]]), np.array([[1.0, 1.0], [0.0, 1.0]]),
                np.array([[1.0], [-1.0]])]
    write_inputs(directory, matrices)
    for order, selected in [("left", "left"), ("right", "right"), ("auto", "right")]:
        check_product(directory, matrices, order, selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generate", type=Path, metavar="DIR", help="write A.bin, B.bin, C.bin and D_ref.bin")
    options = parser.parse_args()
    if options.generate is None:
        with tempfile.TemporaryDirectory() as tmp:
            test_reference(Path(tmp))
    else:
        options.generate.mkdir(parents=True, exist_ok=True)
        a, b, c = rectangular_matrices((4, 3, 5, 2))
        write_inputs(options.generate, (a, b, c))
        write_matrix(options.generate / "D_ref.bin", (a @ b) @ c)
