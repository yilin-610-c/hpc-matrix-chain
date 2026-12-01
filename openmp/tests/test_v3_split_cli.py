"""Split planning, CLI validation, and fixed-team determinism against an oracle."""
import json
from pathlib import Path
import re
import tempfile

from test_correctness import decode, encode, matrices, residual
from test_v2_variants import BENCH, base, options, reference, run


def plan(output):
    lines = [line for line in output.splitlines() if line.startswith('SPLIT ')]
    assert len(lines) == 1, output
    match = re.fullmatch(r'SPLIT first=([1-9][0-9]*) second=([1-9][0-9]*) mode=(auto|off)', lines[0])
    assert match, lines
    return int(match[1]), int(match[2]), match[3]


def main():
    checks = 0
    with tempfile.TemporaryDirectory(prefix='v3_split_') as folder:
        paths = [Path(folder) / f'{name}.bin' for name in 'ABCD']
        for dims, assoc in (((20, 6, 29, 3), 'right'), ((3, 29, 6, 20), 'left')):
            for mode in ('uniform', 'cancellation', 'integer'):
                mats = matrices(dims, mode, 3032)
                for path, mat in zip(paths, mats): path.write_bytes(encode(mat))
                expected = reference(mats, assoc)
                for threads in (2, 3, 8):
                    first = None
                    for schedule in ('static', 'static,3', 'dynamic,1', 'guided,2'):
                        for repeat in range(2):
                            args = options('omp', 'packed', assoc, 7, threads, schedule)
                            result = run(base(paths) + args + ['--split', 'auto'])
                            parts = plan(result.stdout)
                            assert parts[0] > 1 and parts[2] == 'auto', parts
                            actual = paths[3].read_bytes()
                            assert residual(decode(actual), expected) < 1e-12
                            if mode == 'integer': assert decode(actual) == expected
                            if first is None: first = actual
                            assert actual == first, (dims, mode, threads, schedule, repeat)
                            checks += 1
        bench_base = [BENCH, '--A', paths[0], '--B', paths[1], '--C', paths[2],
                      '--warmups', '0', '--repeats', '1', '--batch', '1', '--memory-only', '0']
        for command in (base(paths), bench_base):
            for impl in ('serial', 'naive'):
                for mode in ('auto', 'off'):
                    run(command + options(impl, 'original', 'auto', 7) + ['--split', mode], expected=1)
                    checks += 1
            valid = command + options('omp', 'packed', 'auto', 7, 3)
            for extra in (['--split', 'bad'], ['--split', '0'], ['--split', 'AUTO'],
                          ['--split'], ['--split', 'auto', '--split', 'off']):
                run(valid + extra, expected=1)
                checks += 1
        for kernel in ('original', 'contiguous', 'packed'):
            for split in ('auto', 'off'):
                args = options('omp', kernel, 'left', 7, 3) + ['--split', split]
                expected_parts = plan(run(base(paths) + args).stdout)
                if kernel != 'packed' or split == 'off': assert expected_parts[:2] == (1, 1)
                row = json.loads(run(bench_base + args).stdout)
                assert (row['first_split'], row['second_split']) == expected_parts[:2]
                assert row['residual'] < 1e-12
                memory_args = bench_base[:-1] + ['1']
                row = json.loads(run(memory_args + args).stdout)
                assert (row['first_split'], row['second_split']) == expected_parts[:2]
                checks += 1
        for dims, expected in (((1792, 96, 1152, 72), (5, 1, 'auto')),
                               ((512, 512, 512, 512), (1, 1, 'auto'))):
            for path, mat in zip(paths, matrices(dims, 'uniform', 3032)):
                path.write_bytes(encode(mat))
            result = run(base(paths) + options('omp', 'packed', 'auto', 128, 8) + ['--verify', 'naive'])
            assert plan(result.stdout) == expected
            error = float(re.search(r'VERIFY_OK r=([^ ]+)', result.stdout)[1])
            assert error < 1e-12
            checks += 1
    print(f'PASS v3 split CLI: {checks} validation/plan/oracle/determinism checks')


if __name__ == '__main__':
    main()
