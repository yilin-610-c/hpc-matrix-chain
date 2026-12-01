"""End-to-end eight-flag CLI check, including 8T and every OpenMP schedule."""

import hashlib
import itertools
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from test_correctness import decode, encode, matrices, multiply, residual

ROOT = Path(__file__).resolve().parents[1]


def main():
    dimensions = (7, 5, 9, 3)  # remainder tiles and multiple reduction panels
    a, b, c = matrices(dimensions, 'integer', 3032)
    expected = {'left': multiply(multiply(a, b), c),
                'right': multiply(a, multiply(b, c))}
    m, k, n, p = dimensions
    selected_auto = ('left' if m*k*n + m*n*p < k*n*p + m*k*p else 'right')
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='1', OMP_DYNAMIC='FALSE')
    env.pop('OMP_THREAD_LIMIT', None)
    count = 0
    with tempfile.TemporaryDirectory(prefix='v2_release_cli_') as folder:
        root = Path(folder)
        inputs = [root / f'{name}.bin' for name in 'ABC']
        for path, matrix in zip(inputs, (a, b, c)):
            path.write_bytes(encode(matrix))
        hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs]
        for assoc, threads, schedule in itertools.product(
                ('left', 'right', 'auto'), (1, 2, 4, 8),
                ('static', 'dynamic,1', 'guided,2')):
            output = root / f'D-{assoc}-{threads}-{schedule}.bin'
            # Exactly the eight suggested flags: no --impl or --kernel.
            command = [ROOT / 'chain_omp', '--A', inputs[0], '--B', inputs[1],
                       '--C', inputs[2], '--D', output, '--block', '4',
                       '--assoc', assoc, '--threads', str(threads),
                       '--schedule', schedule]
            result = subprocess.run(list(map(str, command)), env=env,
                                    capture_output=True, text=True, timeout=30)
            assert result.returncode == 0, (command, result.stdout, result.stderr)
            selected = selected_auto if assoc == 'auto' else assoc
            assert f'impl=omp kernel=packed verify=none' in result.stdout
            assert f'selected={selected}' in result.stdout
            assert f'actual_first={threads} actual_second={threads}' in result.stdout
            assert 'TIME chain_seconds=' in result.stdout
            assert decode(output.read_bytes()) == expected[selected]
            assert [hashlib.sha256(path.read_bytes()).hexdigest() for path in inputs] == hashes
            if (assoc, threads, schedule) == ('auto', 8, 'static'):
                reference = root / 'independent-reference.bin'
                reference.write_bytes(encode(expected[selected]))
                check = subprocess.run([sys.executable, str(ROOT / 'tools/verify_output.py'),
                                        str(output), str(reference)], capture_output=True,
                                       text=True, timeout=30)
                assert check.returncode == 0 and 'PASS' in check.stdout, check.stderr
                assert residual(decode(output.read_bytes()), expected[selected]) == 0
                damaged = root / 'damaged-output.bin'
                payload = bytearray(output.read_bytes())
                payload[-1] ^= 1
                damaged.write_bytes(payload)
                rejected = subprocess.run([sys.executable, str(ROOT / 'tools/verify_output.py'),
                                           str(damaged), str(reference)], capture_output=True,
                                          text=True, timeout=30)
                assert rejected.returncode != 0 and 'checksum mismatch' in rejected.stderr
            count += 1
    print(f'PASS release CLI: {count} exact-oracle eight-flag calls; 1/2/4/8T, '
          '3 schedules, left/right/auto, input and output format')


if __name__ == '__main__':
    main()
