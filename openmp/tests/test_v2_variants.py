"""Independent v2 CLI/benchmark oracle; official ZIP runs only via --course-zip."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import zipfile

from test_correctness import decode, encode, matrices, multiply, residual

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / 'chain_omp'
BENCH = ROOT / 'build/bench_chain'
VARIANTS = list(itertools.product(('naive', 'serial', 'omp'), ('original', 'contiguous')))
VARIANTS += [('serial', 'packed'), ('omp', 'packed')]


def run(command, expected=0):
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS='1', OMP_DYNAMIC='TRUE', OMP_SCHEDULE='guided,7')
    env.pop('OMP_THREAD_LIMIT', None)
    result = subprocess.run(list(map(str, command)), cwd=ROOT, env=env,
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == expected, (command, result.stdout, result.stderr)
    return result


def reference(mats, assoc):
    a, b, c = mats
    return multiply(multiply(a, b), c) if assoc == 'left' else multiply(a, multiply(b, c))


def base(paths):
    return [BINARY, '--A', paths[0], '--B', paths[1], '--C', paths[2], '--D', paths[3]]


def options(impl, kernel, assoc, block, threads=2, schedule='static'):
    result = ['--impl', impl, '--kernel', kernel, '--assoc', assoc]
    if impl != 'naive': result += ['--block', str(block)]
    if impl == 'omp': result += ['--threads', str(threads), '--schedule', schedule]
    return result


def check_case(folder, dims, mode, block, seed, counts, selected_by_variant,
               omp_configs=((2, 'static'),)):
    mats = matrices(dims, mode, seed)
    paths = [folder / (name + '.bin') for name in 'ABCD']
    for path, matrix in zip(paths, mats): path.write_bytes(encode(matrix))
    hashes = [hashlib.sha256(p.read_bytes()).hexdigest() for p in paths[:3]]
    m, k, n, p = dims
    auto = 'left' if m*k*n + m*n*p < k*n*p + m*k*p else 'right'
    exact = mode in ('integer', 'zero', 'identity')
    for assoc in ('left', 'right', 'auto'):
        selected = auto if assoc == 'auto' else assoc
        expected = reference(mats, selected)
        for impl, kernel in VARIANTS:
            configs = omp_configs if impl == 'omp' else ((1, 'static'),)
            for threads, schedule in configs:
                paths[3].write_bytes(b'old-output-to-replace')
                result = run(base(paths) + options(impl, kernel, assoc, block, threads, schedule))
                assert f'impl={impl} kernel={kernel} verify=none' in result.stdout
                assert f'selected={selected}' in result.stdout
                assert 'VERIFY_SKIPPED mode=none' in result.stdout
                assert f'actual_first={threads} actual_second={threads}' in result.stdout
                actual = decode(paths[3].read_bytes())
                error = residual(actual, expected)
                assert math.isfinite(error) and error < 1e-12, (dims, mode, assoc, impl, kernel, error)
                if exact: assert actual == expected, (dims, mode, assoc, impl, kernel)
                assert [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths[:3]] == hashes
                key = f'{impl}/{kernel}'
                counts[key] += 1
                selected_by_variant[(key, selected)] += 1
    return paths


def course_checks(folder, archive_path, counts):
    if archive_path is None:
        print('SKIP official course samples: pass --course-zip PATH to run them (0 checks).')
        return
    if not archive_path.is_file(): raise FileNotFoundError(archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.namelist()
        assert all(Path(name).parts and Path(name).parts[0] == 'Project1_Test_Samples'
                   and '..' not in Path(name).parts for name in members)
        archive.extractall(folder / 'course')
    root = folder / 'course/Project1_Test_Samples'
    for name, block in (('case01_small', 2), ('case02_remainders', 4), ('case03_skinny', 7)):
        case = root / name
        for assoc in ('left', 'right', 'auto'):
            mats = [decode((case / f'{letter}.bin').read_bytes()) for letter in 'ABC']
            m, k, n, p = len(mats[0]), len(mats[0][0]), len(mats[1][0]), len(mats[2][0])
            selected = assoc if assoc != 'auto' else ('left' if m*k*n+m*n*p < k*n*p+m*k*p else 'right')
            supplied = decode((case / f'D_{selected}_ref.bin').read_bytes())
            assert residual(supplied, reference(mats, selected)) < 1e-8
            for impl, kernel in VARIANTS:
                output = folder / f'{name}-{assoc}-{impl}-{kernel}.bin'
                paths = [case / f'{letter}.bin' for letter in 'ABC'] + [output]
                run(base(paths) + options(impl, kernel, assoc, block, 2, 'guided,1'))
                assert residual(decode(output.read_bytes()), supplied) < 1e-8
                counts[f'{impl}/{kernel}'] += 1
    print(f'PASS official course samples: {sum(counts.values())} variant checks from {archive_path}')


def reject_checks(folder, paths):
    original = [p.read_bytes() for p in paths[:3]]
    sentinel = b'preserve-existing-output'
    count = 0
    def rejected(command, needle=None):
        nonlocal count
        paths[3].write_bytes(sentinel)
        result = run(command, expected=1)
        assert result.stderr and paths[3].read_bytes() == sentinel
        if needle: assert needle in result.stderr, result.stderr
        count += 1
    for bad in (
        ['--impl', 'naive', '--verify', 'naive'],
        ['--impl', 'naive', '--kernel', 'packed'],
        ['--impl', 'naive', '--block', '2'],
        ['--impl', 'serial', '--block', '2', '--threads', '2'],
        ['--impl', 'serial', '--block', '2', '--schedule', 'static'],
        ['--impl', 'omp', '--block', '2'],
        ['--impl', 'omp', '--block', '0', '--threads', '2'],
        ['--impl', 'omp', '--block', '2', '--threads', '2', '--schedule', 'dynamic,0'],
        ['--impl', 'parallel', '--block', '2', '--threads', '2'],
        ['--impl', 'bad', '--block', '2', '--threads', '2'],
        ['--impl', 'serial', '--kernel', 'bad', '--block', '2'],
        ['--impl', 'serial', '--block', '2', '--verify', 'bad'],
        ['--bogus', '1'],
    ):
        rejected(base(paths) + bad)
    valid = base(paths) + options('serial', 'contiguous', 'auto', 2)
    for index in range(3):
        payload = bytearray(original[index]); payload[40] ^= 1
        paths[index].write_bytes(payload)
        rejected(valid, 'checksum mismatch')
        paths[index].write_bytes(original[index])
        for value in (math.nan, math.inf, -math.inf):
            mat = decode(original[index]); mat[0][0] = value
            paths[index].write_bytes(encode(mat))
            rejected(valid, 'nonfinite matrix input')
        paths[index].write_bytes(original[index])
    # Dimension mismatch is an input failure, before output creation.
    paths[1].write_bytes(encode([[1.0]]))
    rejected(valid, 'incompatible chain')
    paths[1].write_bytes(original[1])
    return count


def benchmark_checks(paths):
    base_args = [BENCH, '--A', paths[0], '--B', paths[1], '--C', paths[2],
                 '--assoc', 'auto', '--warmups', '0', '--repeats', '1', '--batch', '1',
                 '--memory-only', '0']
    rejected = run(base_args + ['--impl', 'parallel', '--block', '2'], expected=1)
    assert 'naive, serial, or omp' in rejected.stderr
    rejected = run(base_args + ['--schema', 'v1', '--impl', 'serial', '--block', '2'], expected=1)
    assert 'unknown option' in rejected.stderr
    rejected = run(base_args + ['--impl', 'serial', '--kernel', 'original', '--block', '2',
                                '--reference', 'serial/original', '--reference-block', '4'], expected=1)
    assert 'cannot verify itself' in rejected.stderr
    rejected = run(base_args + ['--impl', 'naive', '--kernel', 'packed'], expected=1)
    assert 'naive does not support packed' in rejected.stderr
    for impl, kernel in VARIANTS:
        cmd = base_args + ['--impl', impl, '--kernel', kernel, '--threads',
                           '2' if impl == 'omp' else '1', '--schedule', 'static']
        if impl != 'naive': cmd += ['--block', '2']
        rows = [json.loads(line) for line in run(cmd).stdout.splitlines()]
        assert len(rows) == 1
        row = rows[0]
        assert row['schema'] == 'v2' and row['implementation'] == impl and row['kernel'] == kernel
        assert row['reference'] == ('serial/original' if (impl, kernel) == ('naive', 'original')
                                    else 'naive/original')
        assert row['residual'] < 1e-8
        run(base(paths) + options(impl, kernel, 'auto', 2))
        output_checksum = struct.unpack('<Q', paths[3].read_bytes()[32:40])[0]
        assert row['checksum'] == str(output_checksum)
    for impl in ('serial', 'omp'):
        rows = [json.loads(line) for line in run(base_args + ['--impl', impl, '--block', '2']).stdout.splitlines()]
        assert rows[0]['kernel'] == 'packed'
    return len(VARIANTS) + 6


def determinism_checks(folder, profile):
    cases = [((17, 13, 19, 11), 'uniform', 7), ((9, 7, 5, 13), 'cancellation', 5)]
    if profile == 'full':
        cases += [((1, 17, 3, 1), 'uniform', 1), ((33, 31, 25, 17), 'uniform', 11),
                  ((7, 9, 11, 5), 'uniform', 128), ((18, 17, 13, 11), 'cancellation', 8)]
    counts, cross_checks = Counter(), 0
    paths = [folder / f'{letter}.bin' for letter in 'ABCD']
    for dims, mode, block in cases:
        for path, mat in zip(paths, matrices(dims, mode, 20261019)):
            path.write_bytes(encode(mat))
        for kernel in ('original', 'contiguous', 'packed'):
            outputs = {}
            for assoc in ('left', 'right'):
                run(base(paths) + options('serial', kernel, assoc, block))
                serial_bytes = paths[3].read_bytes()
                outputs[assoc] = decode(serial_bytes)
                for threads, schedule in itertools.product((1, 2, 3, 8, 13),
                        ('static', 'static,3', 'dynamic,1', 'guided,2')):
                    result = run(base(paths) + options('omp', kernel, assoc, block, threads, schedule) + ['--split', 'off'])
                    assert f'actual_first={threads} actual_second={threads}' in result.stdout
                    assert paths[3].read_bytes() == serial_bytes, (dims, kernel, assoc, block, threads, schedule)
                    counts[kernel] += 1
            assert residual(outputs['left'], outputs['right']) < 1e-12, (dims, kernel)
            cross_checks += 1
    print(f'PASS blocked bitwise determinism ({profile}): {dict(counts)}; '
          f'left/right cross-checks: {cross_checks}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile', choices=('quick', 'full'), default='quick')
    parser.add_argument('--course-zip', type=Path, help='Explicit path to private course sample ZIP')
    args = parser.parse_args()
    counts, selected = Counter(), Counter()
    with tempfile.TemporaryDirectory(prefix='v2_variants_') as temporary:
        root = Path(temporary)
        cases = [
            ('singleton', (1, 1, 1, 1), 'integer', 1),
            ('rect_remainder', (7, 5, 9, 3), 'integer', 4),
            ('square_exact', (4, 4, 4, 4), 'uniform', 2),
            ('skinny', (1, 17, 3, 1), 'integer', 3),
            ('wide', (3, 4, 19, 2), 'uniform', 32),
            ('asymmetric_right', (17, 3, 23, 2), 'integer', 1),
            ('asymmetric_left', (2, 23, 3, 17), 'integer', 5),
            ('tie', (2, 3, 6, 3), 'uniform', 2),
            ('near_tie_left', (3, 4, 7, 17), 'integer', 4),
            ('near_tie_right', (3, 4, 17, 7), 'integer', 4),
            ('zero', (5, 7, 3, 6), 'zero', 2),
            ('identity', (5, 5, 5, 5), 'identity', 3),
            ('cancellation', (9, 7, 5, 3), 'cancellation', 4),
        ]
        if args.profile == 'full':
            cases += [(f'{name}_{seed}', dims, mode, block) for name, dims, mode, block in cases
                      for seed in (9173, 12019)]
        for index, (name, dims, mode, block) in enumerate(cases):
            folder = root / name; folder.mkdir()
            check_case(folder, dims, mode, block, 3032 + index, counts, selected)
        path = root / 'rect_remainder'
        paths = [path / f'{letter}.bin' for letter in 'ABCD']
        # End-to-end OpenMP scheduling: each mode, chunk, and 1/2/4 teams.
        schedule_folder = root / 'omp_grid'; schedule_folder.mkdir()
        configs = tuple(itertools.product((1, 2, 4),
                         ('static', 'static,2', 'dynamic', 'dynamic,1', 'guided', 'guided,2')))
        check_case(schedule_folder, (7, 5, 9, 3), 'integer', 2, 8383,
                   counts, selected, configs)
        assert 'impl=omp kernel=packed verify=none' in run(
            base(paths) + ['--block', '4', '--threads', '2']).stdout
        assert 'impl=naive kernel=original verify=none' in run(
            base(paths) + ['--impl', 'naive']).stdout
        assert 'VERIFY_OK r=' in run(base(paths) + options('serial', 'contiguous', 'auto', 4)
                                     + ['--verify', 'naive']).stdout
        invalid = reject_checks(root, paths)
        bench = benchmark_checks(paths)
        deterministic = root / 'deterministic'; deterministic.mkdir()
        determinism_checks(deterministic, args.profile)
        course = Counter(); course_checks(root, args.course_zip, course)
    for variant in VARIANTS:
        key = '/'.join(variant)
        assert counts[key] > 0 and selected[(key, 'left')] > 0 and selected[(key, 'right')] > 0
    print('PASS v2 independent: ' + json.dumps(dict(sorted(counts.items())), sort_keys=True))
    print(f'PASS v2 invalid-input checks: {invalid}; CLI/benchmark identity: {bench}; official: {sum(course.values())}')


if __name__ == '__main__': main()
