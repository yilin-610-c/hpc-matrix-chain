"""Independent format fixtures using only the Python standard library."""

from pathlib import Path
import math
import struct
import subprocess
import sys
import tempfile


def encode(rows, cols, values):
    payload = struct.pack(f"<{len(values)}d", *values)
    checksum = 0
    for (bits,) in struct.iter_unpack("<Q", payload):
        checksum ^= bits
    return struct.pack("<8sIIQQQ", b"DSAA3032", 1, 1, rows, cols, checksum) + payload


def main():
    binary = Path(sys.argv[1] if len(sys.argv) > 1 else "build/io_probe").resolve()
    checks = 0

    def run(*args, error=None):
        nonlocal checks
        result = subprocess.run([str(binary), *map(str, args)], capture_output=True, text=True)
        if error is None:
            assert result.returncode == 0, result.stderr
        else:
            assert result.returncode != 0, f"Accepted corrupt input: {args}"
            assert error in result.stderr, result.stderr
        checks += 1
        return result

    with tempfile.TemporaryDirectory(prefix="chain_matrix_io_") as folder:
        root = Path(folder)
        demo = root / "demo.dsaa3032mat"
        result = run("demo", demo)
        expected = encode(2, 3, [1, 4, 2, 5, 3, 6])
        assert demo.read_bytes() == expected, "Writer differs from independent format fixture"
        assert "column-major payload: 1 4 2 5 3 6" in result.stdout
        assert demo.stat().st_size == 88

        # Include non-square, skinny, signed-zero, and multi-buffer payloads.
        for rows, cols in [(1, 1), (1, 9), (7, 5), (9, 1), (97, 103)]:
            values = [((i * 17) % 31 - 15) / 8 for i in range(rows * cols)]
            values[0] = -0.0
            fixture = encode(rows, cols, values)
            source, target = root / "input.mat", root / "output.mat"
            source.write_bytes(fixture)
            run("read", source, target)
            assert target.read_bytes() == fixture, "Round trip changed file bytes"
            if (rows, cols) == (7, 5):
                assert len(fixture) == 320

        mutations = []
        for offset, width, value, error in [
            (0, 1, 0, "magic"), (8, 4, 2, "version"),
            (12, 4, 0, "flags"), (12, 4, 3, "flags"),
            (16, 8, 0, "positive"), (24, 8, 0, "positive"),
            (16, 8, 3, "length"),
            (16, 8, (1 << 64) - 1, "overflow"),
        ]:
            damaged = bytearray(expected)
            damaged[offset:offset + width] = value.to_bytes(width, "little")
            mutations.append((damaged, error))
        for offset in (32, 40):
            damaged = bytearray(expected)
            damaged[offset] ^= 1
            mutations.append((damaged, "checksum"))
        mutations += [(expected[:20], "header"), (expected[:-1], "length"),
                      (expected + b"x", "length"), (b"", "header")]
        for data, error in mutations:
            bad = root / "bad.mat"
            bad.write_bytes(data)
            run("read", bad, error=error)
        for value in (math.nan, math.inf, -math.inf):
            bad = root / "nonfinite.mat"
            bad.write_bytes(encode(1, 1, [value]))
            run("read", bad, error="nonfinite matrix input")
        run("read", root / "missing.mat", error="cannot open")
        run("demo", root / "missing-dir" / "out.mat", error="cannot open")
    print(f"PASS: {checks} I/O checks, including independent byte fixtures and corrupt files")


if __name__ == "__main__":
    main()
