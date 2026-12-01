"""Check file-backed benchmark references without changing the compute path."""
import json
from pathlib import Path
import tempfile

from test_correctness import encode, matrices
from test_v2_variants import BENCH, base, options, run


def main():
    checks = 0
    with tempfile.TemporaryDirectory(prefix='v3_reference_') as temporary:
        paths = [Path(temporary)/(name+'.bin') for name in 'ABCD']
        for path,mat in zip(paths,matrices((9,7,11,5),'uniform',3032)):
            path.write_bytes(encode(mat))
        reference = Path(temporary)/'reference.bin'
        for impl,kernel,ref in (('serial','original','naive/original'),
                               ('serial','packed','serial/original'),
                               ('omp','packed','serial/original'),
                               ('naive','original','serial/original')):
            ref_impl,ref_kernel = ref.split('/')
            run(base(paths[:3]+[reference])+options(ref_impl,ref_kernel,'right',3))
            command = [BENCH,'--A',paths[0],'--B',paths[1],'--C',paths[2],
                       '--warmups','2','--repeats','1','--batch','1','--memory-only','0',
                       '--reference',ref]+options(impl,kernel,'right',3,2)
            if ref_impl=='serial': command += ['--reference-block','3']
            direct = [json.loads(line) for line in run(command).stdout.splitlines()]
            cached = [json.loads(line) for line in run(command+['--reference-file',reference]).stdout.splitlines()]
            assert [r['phase'] for r in cached]==['warmup','warmup','measure']
            assert all(r['residual']<1e-12 for r in cached)
            for left,right in zip(direct,cached):
                for key in ('checksum','reference_checksum','selected','actual_first','actual_second'):
                    assert left[key]==right[key],key
            reference.write_bytes(encode([[0.0]*5 for _ in range(9)]))
            bad = run(command+['--reference-file',reference],expected=1)
            assert 'failed same-association verification' in bad.stderr
            reference.write_bytes(b'invalid')
            run(command+['--reference-file',reference],expected=1)
            checks += 3
        print(f'PASS v3 reference files: {checks} direct/cached/incorrect/corrupt checks')


if __name__=='__main__': main()
