"""Independently compare two course-format matrices with a finite Frobenius residual."""

import argparse
import math
from pathlib import Path
import struct


def read_matrix(path):
    data = Path(path).read_bytes()
    if len(data) < 40:
        raise ValueError(f'{path}: truncated header')
    magic, version, flags, rows, cols, checksum = struct.unpack('<8sIIQQQ', data[:40])
    if (magic, version, flags) != (b'DSAA3032', 1, 1) or not rows or not cols:
        raise ValueError(f'{path}: invalid matrix header')
    if len(data) != 40 + 8 * rows * cols:
        raise ValueError(f'{path}: invalid payload length')
    observed_checksum = 0
    for (bits,) in struct.iter_unpack('<Q', data[40:]):
        observed_checksum ^= bits
    if observed_checksum != checksum:
        raise ValueError(f'{path}: checksum mismatch')
    values = struct.unpack(f'<{rows * cols}d', data[40:])
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f'{path}: nonfinite payload')
    return (rows, cols), values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('actual', type=Path)
    parser.add_argument('reference', type=Path)
    args = parser.parse_args()
    actual_shape, actual = read_matrix(args.actual)
    reference_shape, reference = read_matrix(args.reference)
    if actual_shape != reference_shape:
        raise ValueError(f'dimension mismatch: {actual_shape} vs {reference_shape}')
    difference_norm = 0.0
    reference_norm = 0.0
    for value, expected in zip(actual, reference):
        difference_norm = math.hypot(difference_norm, value - expected)
        reference_norm = math.hypot(reference_norm, expected)
    residual = difference_norm / (reference_norm + 1e-30)
    print(f'shape={actual_shape[0]}x{actual_shape[1]} residual={residual:.17e} '
          f"{'PASS' if residual < 1e-8 else 'FAIL'}")
    if residual >= 1e-8:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
