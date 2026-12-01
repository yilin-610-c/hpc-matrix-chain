"""Deterministic course-format inputs; existing files are verified, never overwritten."""
import argparse
from file_hash import sha256_file
import json
from pathlib import Path
import platform
import random
import re
import struct

GENERATOR_VERSION = 'v2-python-random-1'
MODES = ('uniform', 'integer', 'zero', 'identity', 'cancellation')


def positive(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError('dimension must be positive')
    return value


def write_matrix(path, rows, cols, generator, mode='uniform'):
    checksum = 0
    with path.open('wb') as f:
        f.write(bytes(40))
        buffer = bytearray()
        for j in range(cols):
            for i in range(rows):
                if mode == 'integer': value = generator.randint(-3, 3)
                elif mode == 'zero': value = 0
                elif mode == 'identity': value = int(i == j)
                elif mode == 'cancellation': value = (-1 if (i+j)%2 else 1)*(1+generator.random()*1e-7)
                else: value = generator.uniform(-1, 1)
                data = struct.pack('<d', value)
                checksum ^= struct.unpack('<Q', data)[0]
                buffer.extend(data)
                if len(buffer) >= 65536:
                    f.write(buffer); buffer.clear()
        f.write(buffer)
        f.seek(0)
        f.write(struct.pack('<8sIIQQQ', b'DSAA3032', 1, 1, rows, cols, checksum))
    return dict(file=path.name, rows=rows, cols=cols, bytes=path.stat().st_size,
                sha256=sha256_file(path))


def expected_file_info(case):
    m,k,n,p=case['dimensions']
    return [('A',m,k),('B',k,n),('C',n,p)]


def verify_case(directory, case):
    manifest_path=directory/'manifest.json'
    if not manifest_path.is_file(): raise ValueError(f'Existing case lacks manifest: {directory}')
    manifest=json.loads(manifest_path.read_text())
    fields=('case_id','generator_version','dimensions','seed','mode')
    if any(manifest.get(key)!=case[key] for key in fields):
        raise ValueError(f'Existing case metadata mismatch: {directory}')
    files=manifest.get('files',[])
    if len(files)!=3: raise ValueError(f'Existing case file list mismatch: {directory}')
    for entry,(letter,rows,cols) in zip(files,expected_file_info(case)):
        path=directory/(letter+'.dsaa3032mat')
        expected_hash=case.get('sha256',{}).get(letter)
        if (entry.get('file')!=path.name or entry.get('rows')!=rows or
            entry.get('cols')!=cols or entry.get('bytes')!=40+8*rows*cols or
            not path.is_file() or path.stat().st_size!=entry.get('bytes') or
            sha256_file(path)!=entry.get('sha256') or
            (expected_hash is not None and entry.get('sha256')!=expected_hash)):
            raise ValueError(f'Existing case/hash mismatch: {path}')
    if sorted(p.name for p in directory.iterdir()) != sorted(['manifest.json']+[x['file'] for x in files]):
        raise ValueError(f'Unexpected files in case directory: {directory}')
    return manifest


def generate_case(directory, case, verify_only=False):
    if case['generator_version']!=GENERATOR_VERSION: raise ValueError('Unsupported generator version')
    if case['mode'] not in MODES or len(case['dimensions'])!=4 or any(int(v)<1 for v in case['dimensions']):
        raise ValueError('Invalid case dimensions or value mode')
    if directory.exists(): return verify_case(directory,case)
    if verify_only: raise FileNotFoundError(directory)
    directory.parent.mkdir(parents=True,exist_ok=True)
    directory.mkdir(exist_ok=False)
    try:
        rng=random.Random(case['seed'])
        files=[write_matrix(directory/(letter+'.dsaa3032mat'),rows,cols,rng,case['mode'])
               for letter,rows,cols in expected_file_info(case)]
        for entry,(letter,_,_) in zip(files,expected_file_info(case)):
            expected_hash=case.get('sha256',{}).get(letter)
            if expected_hash is not None and entry['sha256']!=expected_hash:
                raise ValueError(f'Generated case hash differs from suite: {case["case_id"]}/{letter}')
        manifest=dict(case_id=case['case_id'],generator_version=GENERATOR_VERSION,
                      dimensions=case['dimensions'],seed=case['seed'],mode=case['mode'],
                      python=platform.python_version(),files=files)
        (directory/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
        return manifest
    except Exception:
        # Keep the failed directory as evidence; a later call refuses to reuse it.
        raise


def load_suite(path):
    suite=json.loads(Path(path).read_text())
    if suite.get('schema') not in ('v2-workloads-1','v2-workloads-2','v2-workloads-3'):
        raise ValueError('Unsupported workload schema')
    cases=suite.get('cases',[])
    ids=[c['case_id'] for c in cases]
    if len(set(ids))!=len(ids): raise ValueError('Duplicate case ID')
    roles={'correctness','pilot','tuning','heldout'}
    for case in cases:
        if not re.fullmatch(r'[a-z0-9][a-z0-9-]*',case['case_id']):
            raise ValueError('Invalid case ID')
        if case.get('role') not in roles or case.get('generator_version')!=GENERATOR_VERSION:
            raise ValueError('Invalid workload role/generator version')
        if set(case.get('sha256',{}))!=set('ABC') or any(len(x)!=64 for x in case['sha256'].values()):
            raise ValueError(f'Missing committed input hashes: {case["case_id"]}')
        if case.get('mode') not in MODES: raise ValueError('Invalid value mode')
        if len(case.get('dimensions',[]))!=4 or any(not isinstance(v,int) or v<=0 for v in case['dimensions']):
            raise ValueError('Invalid dimensions')
    for left,right in (('correctness','pilot'),('correctness','tuning'),
                       ('correctness','heldout'),('pilot','tuning'),('pilot','heldout'),
                       ('tuning','heldout')):
        a=[c for c in cases if c['role']==left]; b=[c for c in cases if c['role']==right]
        if {c['seed'] for c in a}&{c['seed'] for c in b}:
            raise ValueError(f'Overlapping {left}/{right} seeds')
        if left=='tuning' and {tuple(c['dimensions']) for c in a}&{tuple(c['dimensions']) for c in b}:
            raise ValueError('Held-out shape overlaps tuning')
    return suite


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',type=Path)
    parser.add_argument('--case',action='append',help='Case ID; repeatable, requires --suite')
    parser.add_argument('--output-root',type=Path,default=Path('build/inputs/v2'))
    parser.add_argument('--verify-only',action='store_true')
    for name,default in [('m',7),('k',5),('n',9),('p',3)]:
        parser.add_argument('--'+name,type=positive,default=default)
    parser.add_argument('--seed',type=int,default=3032)
    parser.add_argument('--mode',choices=MODES,default='uniform')
    parser.add_argument('--output-dir',type=Path,default=Path('build/example'))
    args=parser.parse_args()
    if args.suite:
        suite=load_suite(args.suite)
        selected=[c for c in suite['cases'] if not args.case or c['case_id'] in args.case]
        if args.case and set(args.case)!={c['case_id'] for c in selected}:
            raise SystemExit('Unknown case ID in --case')
        for case in selected:
            manifest=generate_case(args.output_root/case['case_id'],case,args.verify_only)
            print(json.dumps(dict(case_id=case['case_id'],sha256={x['file'][0]:x['sha256'] for x in manifest['files']})))
    else:
        if args.case: raise SystemExit('--case requires --suite')
        case=dict(case_id='direct',generator_version=GENERATOR_VERSION,
                  dimensions=[args.m,args.k,args.n,args.p],seed=args.seed,mode=args.mode)
        print(json.dumps(generate_case(args.output_dir,case,args.verify_only)))


if __name__=='__main__': main()
