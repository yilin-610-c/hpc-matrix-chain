"""Check Hybrid teams, schedules, empty rows, and numerical agreement with Pure MPI."""

import os
from pathlib import Path
import re
import tempfile

import numpy as np

from generate_mpi_test import generate
from verify_all_variants import invoke, options, naive, timing_check
from verify_mpi_output import read_checked
from test_naive_reference import write_inputs


def launch(directory, ranks, threads, schedule, order, impl="hybrid", io="collective", replicated="root", exchange="x1"):
    args = options(directory, order, io, replicated, exchange, block=7)
    args += ["--impl", impl, "--threads", str(threads), "--schedule", schedule]
    return invoke(["mpirun", "--oversubscribe", "--bind-to", "none", "-np", str(ranks), *args])


def check_team(text, threads):
    for phase in (1, 2):
        match = re.search(fr"team{phase}_max=(\d+)", text)
        assert match and int(match[1]) == threads, text


def suite(directory):
    os.environ["OMP_DYNAMIC"] = "FALSE"
    os.environ["OMP_THREAD_LIMIT"] = "64"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OMP_PROC_BIND"] = "FALSE"
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"
    generate(directory, 67, 69, 11, 9)
    ref = read_checked(directory / "D_ref.bin")
    count = 0
    for order in ("left", "right"):
        launch(directory, 64, 1, "static", order, impl="mpi")
        pure = read_checked(directory / "D.bin")
        np.testing.assert_array_equal(pure, ref)
        count += 1
        for index, (ranks, threads) in enumerate(((1, 64), (2, 32), (4, 16), (8, 8), (16, 4), (32, 2), (64, 1))):
            schedule = ("static", "dynamic,2", "guided,2")[index % 3]
            exchange = "x2" if index % 2 else "x1"
            text = launch(directory, ranks, threads, schedule, order,
                          replicated="parallel" if index % 2 else "root", exchange=exchange)
            np.testing.assert_array_equal(read_checked(directory / "D.bin"), pure)
            check_team(text, threads)
            timing_check(text, order, exchange, 69, 9)
            count += 1
            print(f"PASS Hybrid {ranks}x{threads} {order} {schedule}", flush=True)
    rng = np.random.default_rng(708)
    for dims, ranks in (((5, 3, 7, 5), 8), ((3, 9, 5, 7), 4)):
        m, k, n, p = dims
        a, b, c = [rng.standard_normal(shape) for shape in ((m, k), (k, n), (n, p))]
        write_inputs(directory, (a, b, c))
        for order in ("left", "right"):
            ref = naive(naive(a, b), c) if order == "left" else naive(a, naive(b, c))
            for schedule in ("static,1", "dynamic,2", "guided,2"):
                text = launch(directory, ranks, 4, schedule, order, io="independent", replicated="parallel", exchange="x2")
                np.testing.assert_allclose(read_checked(directory / "D.bin"), ref, rtol=0, atol=1e-8)
                check_team(text, 4)
                count += 1
    for flag, value in (("--threads", "2"), ("--schedule", "guided,2")):
        base = options(directory, "right", "collective", "root", "x1") + ["--impl", "hybrid"]
        invoke(["mpirun", "--oversubscribe", "--bind-to", "none", "-np", "1", *base,
                ":", "-np", "1", *base, flag, value], success=False, error="MPI ranks must agree")
        count += 1
    print(f"Hybrid: {count} checks passed.", flush=True)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="p2-hybrid-") as temporary:
        suite(Path(temporary))
