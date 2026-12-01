"""Check repetition statistics, stage boundaries, and unchanged result bytes."""
import json
import math
from pathlib import Path
import statistics
import tempfile

from test_v2_variants import base, options, run, BENCH
from test_correctness import encode, matrices


def main():
    checks = 0
    with tempfile.TemporaryDirectory(prefix='v3_cli_') as folder:
        paths = [Path(folder) / f'{name}.bin' for name in 'ABCD']
        for path, mat in zip(paths, matrices((17, 13, 19, 11), 'uniform', 3032)):
            path.write_bytes(encode(mat))
        for impl in ('naive', 'serial', 'omp'):
            kernel = 'original' if impl == 'naive' else 'packed'
            command = base(paths) + options(impl, kernel, 'auto', 7, 3, 'dynamic,1')
            run(command)
            expected = paths[3].read_bytes()
            for repeats in (1, 2, 3, 4):
                result = run(command + ['--repeat', str(repeats)])
                lines = result.stdout.splitlines()
                samples = [float(x) for x in next(x for x in lines if x.startswith('TIME_SAMPLES ')).split()[1].split(',')]
                total = float(next(x for x in lines if x.startswith('TIME chain_seconds=')).split('=')[1])
                stages = [float(x.split('=')[1]) for x in next(x for x in lines if x.startswith('STAGES ')).split()[1:]]
                assert len(samples) == repeats and all(math.isfinite(x) and x > 0 for x in samples)
                assert total == statistics.median(samples), (samples, total)
                assert len(stages) == 2 and all(0 < x <= max(samples) for x in stages)
                if repeats == 1: assert sum(stages) <= total
                assert paths[3].read_bytes() == expected
                checks += 1
            for value in ('0', '-1', 'no', '1.5', '18446744073709551616'):
                run(command + ['--repeat', value], expected=1)
                assert paths[3].read_bytes() == expected
                checks += 1
            for extra in (['--repeat'], ['--repeat', '2', '--repeat', '3']):
                run(command + extra, expected=1)
                assert paths[3].read_bytes() == expected
                checks += 1
        command = [BENCH, '--A', paths[0], '--B', paths[1], '--C', paths[2],
                   '--impl', 'omp', '--kernel', 'packed', '--block', '7', '--threads', '3',
                   '--assoc', 'auto', '--warmups', '1', '--repeats', '2', '--batch', '2',
                   '--memory-only', '0']
        rows = [json.loads(line) for line in run(command).stdout.splitlines()]
        assert [row['phase'] for row in rows] == ['warmup', 'measure', 'measure']
        for row in rows:
            assert row['first_seconds'] > 0 and row['second_seconds'] > 0
            assert row['first_seconds'] + row['second_seconds'] <= row['seconds']
            checks += 1
    print(f'PASS v3 CLI timing: {checks} repetition/validation/stage checks')


if __name__ == '__main__':
    main()
