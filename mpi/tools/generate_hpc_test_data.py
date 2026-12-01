"""Generate small MPI-IO smoke fixtures and exact NumPy reference outputs."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from generate_mpi_test import generate


def generate_smoke_data(destination):
    destination.mkdir(parents=True, exist_ok=True)
    for label, dims in [("tiny", (12, 8, 10, 6)), ("zero", (5, 4, 6, 3))]:
        with TemporaryDirectory(dir=destination) as scratch:
            source = Path(scratch)
            generate(source, *dims)
            for matrix in ("A", "B", "C", "D_ref"):
                output = destination / f"{matrix}_{label}.bin"
                (source / f"{matrix}.bin").replace(output)
                print(f"{output.name}  {output.stat().st_size} bytes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    generate_smoke_data(parser.parse_args().destination)
