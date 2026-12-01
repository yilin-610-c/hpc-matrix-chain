"""Check shared windows, both T publication paths, virtual domains, and coordinated errors."""

import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from corrupt_checksum import corrupt_checksum
from generate_mpi_test import generate
from test_naive_reference import write_matrix
from verify_all_variants import invoke, options
from verify_mpi_output import read_checked
from verify_three_impls import launch, check_timing


def check_exchange(directory):
    source = directory / 'shared_exchange.cpp'
    source.write_text(r'''
#include "shm.hpp"
#include <climits>
#include <iostream>
#include <stdexcept>
int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int result = 0;
    try {
        for (int k : {1, 2, 7, 11}) for (int p : {1, 3, 5}) for (bool copy : {false, true}) {
            SharedOperandStore store(MPI_COMM_WORLD, 3);
            store.allocate_T(k, p);
            Partition part(rank, size, k);
            Timer timer(MPI_COMM_WORLD);
            std::vector<double> local(part.m_local * p);
            for (int j = 0; j < p; ++j) for (int i = 0; i < part.m_local; ++i) {
                const double value = 1000*j + part.row_offset + i + 1;
                if (copy) local[i + j*part.m_local] = value;
                else store.T_ptr()[part.row_offset + i + j*k] = value;
            }
            if (copy) store.publish_T_copy(local, part, p, timer);
            else store.publish_T_direct(part, p, timer);
            bool valid = true;
            for (int j = 0; j < p; ++j) for (int i = 0; i < k; ++i)
                valid = valid && store.T_ptr()[i + j*k] == 1000*j + i + 1;
            if (!checkpoint_ready(valid, MPI_COMM_WORLD)) throw std::runtime_error("T layout mismatch");
        }
        SharedOperandStore store(MPI_COMM_WORLD);
        bool rejected = false;
        try { store.allocate_T(INT_MAX, 2); } catch (const std::runtime_error&) { rejected = true; }
        if (!checkpoint_ready(rejected, MPI_COMM_WORLD)) throw std::runtime_error("overflow accepted");
        if (rank == 0) std::cout << "PASS 24 shared T layouts and count-limit rejection\n";
    } catch (const std::exception& e) {
        if (rank == 0) std::cerr << e.what() << '\n';
        result = 1;
    }
    MPI_Finalize();
    return result;
}
''')
    binary = directory / 'shared_exchange'
    result = subprocess.run(['mpicxx', '-std=c++17', '-O2', '-Isrc', '-Isrc/kernel', str(source),
                             'src/shm.cpp', 'src/mpi_io.cpp', 'src/partition.cpp', 'src/timing.cpp',
                             'src/kernel/matrix_io.cpp', '-o', str(binary)], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr
    print(invoke(['mpirun', '--oversubscribe', '--bind-to', 'none', '-np', '8', str(binary)]), end='', flush=True)
    return 25


def suite(directory):
    count = check_exchange(directory)
    for dims, ranks in (((10, 7, 9, 5), 4), ((5, 3, 7, 3), 8), ((3, 9, 5, 7), 4), ((1, 1, 1, 1), 1)):
        m, k, n, p = dims
        generate(directory, *dims)
        ref = read_checked(directory / 'D_ref.bin')
        for order in ('left', 'right'):
            for groups in (1, 3):
                for write in ('copy', 'direct'):
                    text = launch(directory, 'shm', ranks=ranks, order=order, write=write, groups=groups,
                                  io='independent' if write == 'copy' else 'collective',
                                  replicated='root' if groups == 1 else 'parallel')
                    np.testing.assert_array_equal(read_checked(directory / 'D.bin'), ref)
                    phases = check_timing(text)
                    if write == 'direct':
                        assert (phases['t_repack'] == 0).all()
                    expected = 8*((k*n if order == 'left' else 0) + n*p + (k*p if order == 'right' else 0))
                    assert f'total_bytes_per_group={expected}' in text, text
                    assert f'groups={min(ranks, groups)} ' in text, text
                    count += 1
                    print(f'PASS SHM {dims} ranks={ranks} groups={groups} {order}/{write}', flush=True)
    generate(directory, 5, 3, 7, 3)
    for operand, order in (('B', 'left'), ('C', 'right'), ('B', 'right')):
        path = directory / f'{operand}.bin'
        original = path.read_bytes()
        corrupt_checksum(path, directory / 'bad.bin')
        path.write_bytes((directory / 'bad.bin').read_bytes())
        (directory / 'D.bin').unlink(missing_ok=True)
        args = options(directory, order, 'collective', 'parallel', 'x2') + ['--impl', 'shm', '--virtual-nodes', '3']
        invoke(['mpirun', '--oversubscribe', '-np', '8', *args], success=False, error='checksum mismatch')
        assert not (directory / 'D.bin').exists()
        path.write_bytes(original)
        count += 1
    c = read_checked(directory / 'C.bin').copy()
    c[-1, -1] = np.inf
    write_matrix(directory / 'C.bin', c)
    args = options(directory, 'right', 'collective', 'root', 'x1') + ['--impl', 'shm', '--virtual-nodes', '3']
    invoke(['mpirun', '--oversubscribe', '-np', '8', *args], success=False, error='nonfinite matrix input')
    count += 1
    for flag, value in (('--shm-t-write', 'wrong'), ('--virtual-nodes', '0')):
        invoke(['mpirun', '-np', '2', *args, flag, value], success=False, error=flag)
        count += 1
    for flag, value in (('--shm-t-write', 'direct'), ('--virtual-nodes', '2')):
        invoke(['mpirun', '--oversubscribe', '-np', '1', *args, ':', '-np', '1', *args, flag, value],
               success=False, error='MPI ranks must agree')
        count += 1
    print(f'SHM: {count} checks passed.', flush=True)


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(prefix='p2-shm-') as temporary:
        suite(Path(temporary))
