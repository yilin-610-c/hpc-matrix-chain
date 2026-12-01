"""Check G1/G2 and X1/X2 numerics, collective errors, memory and timing accounting."""

import argparse
import itertools
from pathlib import Path
import re
import subprocess
import tempfile

import numpy as np

from corrupt_checksum import corrupt_checksum
from generate_mpi_test import generate
from test_naive_reference import write_inputs, write_matrix
from verify_mpi_output import read_checked


PHASES = ("open_header io_A io_B io_C comm_B comm_C checksum allocation gemm1 "
          "t_comm t_repack t_setup gemm2 sync io_D other compute t_exchange e2e").split()


def invoke(command, success=True, error=None):
    result = subprocess.run(["timeout", "-k", "5s", "180s", *command], capture_output=True, text=True)
    if success:
        assert result.returncode == 0, result.stdout + result.stderr
    else:
        assert result.returncode == 1, result.stdout + result.stderr
        assert error in result.stderr, result.stderr
    return result.stdout


def options(directory, order, io, replicated, exchange, block=3):
    args = ["./chain_mpi", "--impl", "mpi", "--order", order, "--io", io,
            "--replicated-io", replicated, "--t-exchange", exchange, "--block", str(block)]
    for name in "ABCD":
        args.extend([f"--{name}", str(directory / f"{name}.bin")])
    return args


def timing_check(text, order, exchange, k, p):
    rows = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) == 4 and parts[0] in PHASES:
            rows[parts[0]] = np.array([float(x) for x in parts[1:]])
    assert set(rows) == set(PHASES), text
    for name, values in rows.items():
        assert np.isfinite(values).all() and (values >= 0).all(), (name, values)
        assert values[0] <= values[1] + 1e-12 and values[1] <= values[2] + 1e-12, (name, values)
    leaves = [v for name, v in rows.items() if name not in ("compute", "t_exchange", "e2e")]
    # Means are additive; independent phase maxima need not be.
    np.testing.assert_allclose(sum(v[1] for v in leaves), rows["e2e"][1], rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(sum(rows[n][1] for n in ("t_comm", "t_repack", "t_setup")),
                               rows["t_exchange"][1], rtol=1e-7, atol=1e-9)
    memory = re.search(r"T_MEMORY temp_buffer_bytes=(\d+) global_buffer_bytes=(\d+)", text)
    assert memory, text
    assert int(memory[1]) == (8*k*p if order == "right" and exchange == "x1" else 0)
    assert int(memory[2]) == (8*k*p if order == "right" else 0)
    if order == "left":
        assert all((rows[n] == 0).all() for n in ("t_exchange", "t_comm", "t_repack", "t_setup"))
    else:
        assert (rows["comm_B"] == 0).all()
    if exchange == "x2":
        assert (rows["t_repack"] == 0).all()


def naive(x, y):
    z = np.zeros((x.shape[0], y.shape[1]))
    for j in range(y.shape[1]):
        for i in range(x.shape[0]):
            for q in range(x.shape[1]):
                z[i, j] += x[i, q] * y[q, j]
    return z


def products(directory, large):
    cases = [((1536, 1024, 768, 512), 4)] if large else [
        ((10, 7, 9, 5), 4), ((5, 3, 7, 3), 8), ((3, 9, 5, 7), 4)]
    passed = 0
    for dims, ranks in cases:
        m, k, n, p = dims
        generate(directory, *dims)
        expected_integer = read_checked(directory / "D_ref.bin")
        fixtures = [False] if large else [False, True]
        for floating in fixtures:
            if floating:
                rng = np.random.default_rng(606)
                a, b, c = [rng.standard_normal(shape) for shape in ((m, k), (k, n), (n, p))]
                write_inputs(directory, (a, b, c))
            outputs = {}
            for order, io, replicated in itertools.product(
                    ("left", "right"), ("independent", "collective"), ("root", "parallel")):
                for exchange in (("x1", "x2") if order == "right" else ("x1",)):
                    text = invoke(["mpirun", "--oversubscribe", "-np", str(ranks),
                                   *options(directory, order, io, replicated, exchange, 128 if large else 3)])
                    actual = read_checked(directory / "D.bin")
                    expected = (naive(naive(a, b), c) if order == "left" else naive(a, naive(b, c))) if floating else expected_integer
                    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-8)
                    key = (order, io)
                    if key in outputs:
                        np.testing.assert_array_equal(actual, outputs[key])
                    outputs[key] = actual
                    timing_check(text, order, exchange, k, p)
                    passed += 1
                    print(f"PASS variants dims={dims} ranks={ranks} float={floating} {order}/{io}/{replicated}/{exchange}", flush=True)
    return passed


def failures(directory):
    generate(directory, 5, 3, 7, 3)
    passed = 0
    for operand, order in (("B", "left"), ("C", "right"), ("B", "right")):
        path = directory / f"{operand}.bin"
        original = path.read_bytes()
        damaged = directory / "corrupt.bin"
        corrupt_checksum(path, damaged)
        path.write_bytes(damaged.read_bytes())
        (directory / "D.bin").unlink(missing_ok=True)
        invoke(["mpirun", "--oversubscribe", "-np", "8", *options(directory, order, "collective", "parallel", "x2")],
               success=False, error="checksum mismatch")
        assert not (directory / "D.bin").exists()
        path.write_bytes(original)
        passed += 1
    c = read_checked(directory / "C.bin").copy()
    c[-1, -1] = np.inf
    write_matrix(directory / "C.bin", c)
    invoke(["mpirun", "--oversubscribe", "-np", "8", *options(directory, "right", "collective", "parallel", "x2")],
           success=False, error="nonfinite matrix input")
    passed += 1
    generate(directory, 5, 3, 7, 3)
    for flag, value in (("--replicated-io", "invalid"), ("--t-exchange", "invalid")):
        invoke(["mpirun", "-np", "2", *options(directory, "right", "collective", "root", "x1"), flag, value],
               success=False, error=f"{flag} must be")
        passed += 1
    # Valid but divergent MPMD arguments must fail before branch-dependent collectives.
    for flag, value in (("--replicated-io", "parallel"), ("--t-exchange", "x2"), ("--block", "7")):
        base = options(directory, "right", "collective", "root", "x1")
        invoke(["mpirun", "--oversubscribe", "-np", "1", *base, ":", "-np", "1", *base, flag, value],
               success=False, error="MPI ranks must agree")
        passed += 1
    print(f"PASS {passed} coordinated error cases", flush=True)
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--large", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="p2-variants-") as temporary:
        directory = Path(temporary)
        count = products(directory, args.large)
        if not args.large:
            count += failures(directory)
    print(f"All {count} variant checks passed (correctness only; no performance thresholds).")
