"""Validate the required CLI, all schedules, actual teams, and independent files."""
from pathlib import Path
import os
import random
import re
import subprocess
import sys
import tempfile

from test_chain import encoded, multiply
from test_matrix_io import encode


def main():
    binary = Path(sys.argv[1] if len(sys.argv) > 1 else "chain_omp").resolve()
    env = os.environ.copy()
    # Explicit CLI settings must override these defaults.
    env.update(OMP_NUM_THREADS="1", OMP_SCHEDULE="guided,7", OMP_DYNAMIC="TRUE")
    env.pop("OMP_THREAD_LIMIT", None)
    checks = 0

    def run(args, error=False, code=None):
        nonlocal checks
        result = subprocess.run([str(binary), *map(str, args)], env=env,
                                capture_output=True, text=True, timeout=30)
        if error:
            assert result.returncode != 0 and result.stderr, (args, result.stdout, result.stderr)
        else:
            assert result.returncode == (0 if code is None else code), (args, result.stdout, result.stderr)
        checks += 1
        return result

    with tempfile.TemporaryDirectory(prefix="chain_cli_") as folder:
        root = Path(folder)
        paths = [root / (name + " sample.dsaa3032mat") for name in "ABCD"]
        rng = random.Random(3032)

        def arguments(assoc="auto", block="2", threads="2", schedule="static"):
            return ["--A", paths[0], "--B", paths[1], "--C", paths[2], "--D", paths[3],
                    "--block", str(block), "--assoc", assoc, "--threads", str(threads),
                    "--schedule", schedule, "--verify", "naive"]

        for m, k, n, p in [(1, 1, 1, 1), (7, 5, 9, 3), (2, 9, 2, 7), (9, 2, 7, 1), (4, 4, 4, 4)]:
            mats = [[[rng.randint(-3, 3) for _ in range(cols)] for _ in range(rows)]
                    for rows, cols in [(m, k), (k, n), (n, p)]]
            for path, matrix in zip(paths, mats):
                path.write_bytes(encoded(matrix))
            expected = encoded(multiply(multiply(mats[0], mats[1]), mats[2]))
            auto = "left" if 2*m*k*n + 2*m*n*p < 2*k*n*p + 2*m*k*p else "right"
            for assoc in ["left", "right", "auto"]:
                for schedule in ["static", "static,2", "dynamic", "dynamic,2", "guided", "guided,2"]:
                    for threads, block in [(1, 1), (2, 3), (4, 64)]:
                        result = run(arguments(assoc, block, threads, schedule))
                        assert paths[3].read_bytes() == expected
                        assert "VERIFY_OK r=" in result.stdout
                        assert "CONFIG impl=omp kernel=packed verify=naive" in result.stdout
                        assert f"selected={auto if assoc == 'auto' else assoc}" in result.stdout
                        assert f"actual_first={threads} actual_second={threads}" in result.stdout
                        assert f"schedule={schedule} block={block}" in result.stdout
                        assert float(re.search(r"chain_seconds=([0-9.eE+-]+)", result.stdout)[1]) >= 0

        valid = arguments()
        for flag in ["--A", "--B", "--C", "--D", "--block", "--threads"]:
            index = valid.index(flag)
            run(valid[:index] + valid[index + 2:], error=True)
        run([], error=True)
        run(valid + ["--threads", "2"], error=True)
        run(valid + ["--unknown", "1"], error=True)
        run(valid[:-1], error=True)
        for flag, values in {
            "--block": ["0", "-1", "1.5", "2x", "", "99999999999999999999999999"],
            "--threads": ["0", "-1", "2x", "2147483648"],
            "--assoc": ["bad"],
            "--schedule": ["auto", "dynamic,0", "guided,-1", "static,", "static,1,2"],
            "--verify": ["bad"],
        }.items():
            for value in values:
                bad = valid.copy(); bad[bad.index(flag) + 1] = value
                run(bad, error=True)
        good_a = paths[0].read_bytes()
        for offset in [0, 8, 12, 32, 40]:
            corrupted = bytearray(good_a); corrupted[offset] ^= 1
            paths[0].write_bytes(corrupted)
            run(valid, error=True)
        for corrupted in [good_a[:20], good_a[:-1], good_a + b"x"]:
            paths[0].write_bytes(corrupted)
            run(valid, error=True)
        paths[0].write_bytes(encode(1, 2, [1, 2]))
        assert "incompatible chain" in run(valid, error=True).stderr
        paths[0].unlink(); run(valid, error=True)
        paths[0].write_bytes(good_a)
        bad_output = valid.copy(); bad_output[7] = root / "missing" / "D.mat"
        run(bad_output, error=True)
        # Rejected nonfinite input must not overwrite an existing output file.
        paths[0].write_bytes(encode(1, 1, [float("inf")]))
        paths[1].write_bytes(encode(1, 1, [1]))
        paths[2].write_bytes(encode(1, 1, [1]))
        paths[3].write_bytes(b"preserve this output")
        result = run(valid, code=1)
        assert "nonfinite matrix input" in result.stderr
        assert paths[3].read_bytes() == b"preserve this output"
        assert "Usage:" in run(["--help"]).stdout
    print(f"PASS: {checks} CLI checks, including environment overrides and independent output files")


if __name__ == "__main__":
    main()
