"""Copy a matrix and flip one bit in its stored XOR checksum."""

import argparse
from pathlib import Path


def corrupt_checksum(source, output):
    if output.exists() and source.samefile(output):
        raise ValueError("choose a separate output path for the corrupted copy")
    data = bytearray(source.read_bytes())
    if len(data) < 40:
        raise ValueError("truncated matrix header")
    data[32] ^= 1
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    corrupt_checksum(args.source, args.output)
