"""Compare same-order outputs across implementations and report available PSS snapshots."""

import os
from pathlib import Path
import re
import tempfile

import numpy as np

from generate_mpi_test import generate
from test_naive_reference import write_inputs
from verify_all_variants import invoke, options, naive, PHASES
from verify_mpi_output import read_checked


def launch(directory, impl, ranks=4, order="right", write="copy", groups=1, io="collective",
           replicated="parallel", exchange="x2", threads=2):
    args = options(directory, order, io, replicated, exchange, block=3)
    args += ["--impl", impl, "--threads", str(threads), "--schedule", "guided,2",
             "--shm-t-write", write, "--virtual-nodes", str(groups)]
    return invoke(["mpirun", "--oversubscribe", "--bind-to", "none", "-np", str(ranks), *args])


def check_timing(text):
    rows = {}
    for line in text.splitlines():
        values = line.split()
        if len(values) == 4 and values[0] in PHASES:
            rows[values[0]] = np.array([float(x) for x in values[1:]])
    assert set(rows) == set(PHASES), text
    for name, values in rows.items():
        assert np.isfinite(values).all() and (values >= 0).all(), (name, values)
        assert values[0] <= values[1] + 1e-12 <= values[2] + 2e-12, (name, values)
    leaf_mean = sum(v[1] for name, v in rows.items() if name not in ('e2e', 'compute', 't_exchange'))
    np.testing.assert_allclose(leaf_mean, rows['e2e'][1], rtol=1e-7, atol=1e-9)
    np.testing.assert_allclose(sum(rows[name][1] for name in ('t_comm', 't_repack', 't_setup')),
                               rows['t_exchange'][1], rtol=1e-7, atol=1e-9)
    return rows


def suite(directory):
    os.environ['OMP_WAIT_POLICY'] = 'PASSIVE'
    os.environ['OMP_PROC_BIND'] = 'FALSE'
    rng = np.random.default_rng(708)
    count = 0
    for dims in ((10, 7, 9, 5), (3, 9, 5, 7)):
        m, k, n, p = dims
        a, b, c = [rng.standard_normal(shape) for shape in ((m, k), (k, n), (n, p))]
        write_inputs(directory, (a, b, c))
        for order in ('left', 'right'):
            ref = naive(naive(a, b), c) if order == 'left' else naive(a, naive(b, c))
            outputs = []
            for impl, write in (('mpi', 'copy'), ('hybrid', 'copy'), ('shm', 'copy'), ('shm', 'direct')):
                text = launch(directory, impl, order=order, write=write)
                output = read_checked(directory / 'D.bin')
                np.testing.assert_allclose(output, ref, rtol=0, atol=1e-8)
                check_timing(text)
                outputs.append(output)
                count += 1
            for output in outputs[1:]:
                np.testing.assert_allclose(output, outputs[0], rtol=0, atol=1e-8)
    generate(directory, 65, 512, 384, 257)
    reference = read_checked(directory / 'D_ref.bin')
    for impl, write in (('mpi', 'copy'), ('hybrid', 'copy'), ('shm', 'copy'), ('shm', 'direct')):
        text = launch(directory, impl, write=write)
        np.testing.assert_array_equal(read_checked(directory / 'D.bin'), reference)
        memory = re.search(r'PSS snapshot=after_output nodes=\d+ total_kib=(\d+)', text)
        if memory:
            print(f'Local PSS snapshot: {impl}/{write}, all ranks total {memory[1]} KiB (no size threshold)', flush=True)
        else:
            assert 'PSS unavailable' in text, text
            print(f'Local PSS unavailable: {impl}/{write}', flush=True)
        count += 1
    print(f'Cross-implementation verification: {count} checks passed.', flush=True)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='p2-three-') as temporary:
        suite(Path(temporary))
