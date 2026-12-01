"""Named A–O coverage with an independent row-major Python oracle and file decoder.
No imports from production generator, C++ verification, or legacy test fixtures.
"""
import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import struct
import subprocess
import tempfile

SCHEDULES = ['static', 'static,1', 'static,4', 'dynamic', 'dynamic,1', 'dynamic,8', 'guided', 'guided,4']
SHAPES = {
    'A_tiny': (2,3,4,2), 'B_distinct': (7,5,9,3),
    'C_remainders_H_left': (3,17,5,19), 'I_right': (19,5,17,3),
    'F_m1_G_row': (1,33,5,7), 'F_k1': (9,1,13,7),
    'F_n1': (9,5,1,7), 'F_p1_G_col': (9,5,13,1),
    'F_all1_L_tiles': (1,1,1,1), 'J_square_tie': (4,4,4,4),
    'J_rect_tie': (2,3,6,3), 'C_exact_blocks': (16,8,16,8),
    'C_above_boundary': (17,9,5,3),
}


def encode(a):
    r,c=len(a),len(a[0]); payload=b''.join(struct.pack('<d',a[i][j]) for j in range(c) for i in range(r))
    checksum=0
    for (bits,) in struct.iter_unpack('<Q',payload): checksum ^= bits
    return struct.pack('<8sIIQQQ',b'DSAA3032',1,1,r,c,checksum)+payload


def decode(data):
    assert len(data)>=40, 'short output header'
    magic,version,flags,r,c,checksum=struct.unpack('<8sIIQQQ',data[:40])
    assert (magic,version,flags)==(b'DSAA3032',1,1) and r>0 and c>0
    assert len(data)==40+8*r*c, 'output size mismatch'
    actual=0
    for (bits,) in struct.iter_unpack('<Q',data[40:]): actual ^= bits
    assert actual==checksum, 'output checksum mismatch'
    v=struct.unpack(f'<{r*c}d',data[40:])
    return [[v[i+j*r] for j in range(c)] for i in range(r)]


def multiply(a,b):
    # Explicit scalar accumulation, independent row-list indexing; exact for small ints.
    out=[]
    for row in a:
        result=[]
        for col in zip(*b):
            s=0
            for x,y in zip(row,col): s += x*y
            result.append(s)
        out.append(result)
    return out


def residual(a,b):
    assert len(a)==len(b) and all(len(x)==len(y) for x,y in zip(a,b))
    av=list(itertools.chain.from_iterable(a)); bv=list(itertools.chain.from_iterable(b))
    assert all(math.isfinite(x) for x in av+bv), 'nonfinite output'
    return math.hypot(*(x-y for x,y in zip(av,bv))) / (math.hypot(*bv)+1e-30)


def matrices(dims,mode,seed):
    rng=random.Random(seed); m,k,n,p=dims
    def value(i,j):
        if mode=='integer': return rng.randint(-3,3)
        if mode=='zero': return 0
        if mode=='identity': return int(i==j)
        if mode=='cancellation': return (-1 if (i+j)%2 else 1)*(1+ rng.random()*1e-7)
        return rng.uniform(-1,1)
    return [[[value(i,j) for j in range(c)] for i in range(r)] for r,c in [(m,k),(k,n),(n,p)]]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',choices=['quick','full'],default='quick')
    parser.add_argument('--case',choices=list(SHAPES))
    parser.add_argument('--binary',type=Path,default=Path('chain_omp'))
    parser.add_argument('--serial',type=Path,default=Path('build/compute_probe'))
    parser.add_argument('--report',type=Path,default=Path('build/correctness/report.json'))
    args=parser.parse_args(); args.binary=args.binary.resolve(); args.serial=args.serial.resolve()
    args.report.parent.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy(); env.update(OMP_NUM_THREADS='1',OMP_DYNAMIC='TRUE',OMP_SCHEDULE='guided,7')
    env.pop('OMP_THREAD_LIMIT',None)
    records=[]; context={}; command=[]
    with tempfile.TemporaryDirectory(prefix='chain_correctness_') as folder:
        root=Path(folder); paths=[root/(s+'.mat') for s in 'ABCD']
        def invoke(cmd,expected_code=0):
            nonlocal command
            command=list(map(str,cmd))
            r=subprocess.run(command,text=True,capture_output=True,env=env,timeout=30)
            context.update(command=command,stdout=r.stdout,stderr=r.stderr,returncode=r.returncode)
            assert r.returncode==expected_code, f'exit={r.returncode}, expected={expected_code}'
            return r
        def cli(assoc='auto',block=2,threads=2,schedule='static'):
            return [args.binary,'--A',paths[0],'--B',paths[1],'--C',paths[2],'--D',paths[3],
                    '--assoc',assoc,'--block',block,'--threads',threads,'--schedule',schedule,
                    '--verify','naive']
        try:
            for case,dims in SHAPES.items():
                if args.case and args.case!=case: continue
                modes=['integer','uniform'] if args.profile=='quick' else ['integer','uniform','zero','identity','cancellation']
                seeds=[3032,9173] if args.profile=='full' else [3032]
                for mode,seed in itertools.product(modes,seeds):
                    mats=matrices(dims,mode,seed)
                    for path,a in zip(paths,mats): path.write_bytes(encode(a))
                    input_hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths[:3]]
                    m,k,n,p=dims; left=2*m*k*n+2*m*n*p; right=2*k*n*p+2*m*k*p
                    blocks=sorted(set([1,2,4,8,16,max(dims)+1]))
                    for assoc in ['left','right','auto']:
                        chosen=assoc if assoc!='auto' else ('left' if left<right else 'right')
                        a,b,c=mats
                        ref=multiply(multiply(a,b),c) if chosen=='left' else multiply(a,multiply(b,c))
                        base=dict(case=case,dims=dims,mode=mode,seed=seed,assoc=assoc,selected=chosen,input_sha256=input_hashes)
                        for impl in ['naive','blocked']:
                            for block in ([1] if impl=='naive' else blocks):
                                context=dict(base,implementation=impl,block=block)
                                paths[3].unlink(missing_ok=True)
                                invoke([args.serial,impl,*paths,assoc,block])
                                out=decode(paths[3].read_bytes()); r=residual(out,ref)
                                assert r<1e-8
                                if mode=='integer': assert out==ref, 'exact integer mismatch'
                                records.append(dict(base,implementation=impl,block=block,residual=r))
                        # Exhaustive cross-product for key integer cases; rotated coverage elsewhere.
                        if args.profile=='full' and mode=='integer' and case in ['A_tiny','C_remainders_H_left','F_all1_L_tiles']:
                            configs=itertools.product(blocks,[1,2,4],SCHEDULES)
                        else:
                            configs=[(block,[1,2,4][(bi+si)%3],s) for bi,block in enumerate(blocks)
                                     for si,s in enumerate(SCHEDULES) if args.profile=='full' or si==bi%8]
                            if args.profile=='quick': configs += [(2,2,s) for s in SCHEDULES]
                        for block,threads,schedule in configs:
                            context=dict(base,implementation='parallel',block=block,threads=threads,schedule=schedule)
                            paths[3].unlink(missing_ok=True)
                            outlog=invoke(cli(assoc,block,threads,schedule))
                            assert f'selected={chosen}' in outlog.stdout
                            assert f'actual_first={threads} actual_second={threads}' in outlog.stdout
                            assert f'schedule={schedule} block={block}' in outlog.stdout
                            match=re.search(r'VERIFY_OK r=(\S+)',outlog.stdout)
                            assert match and math.isfinite(float(match[1])) and float(match[1])<1e-8
                            out=decode(paths[3].read_bytes()); r=residual(out,ref)
                            assert r<1e-8, f'independent residual={r}'
                            if mode=='integer': assert out==ref
                            t1,t2=((math.ceil(m/block)*math.ceil(n/block),math.ceil(m/block)*math.ceil(p/block))
                                   if chosen=='left' else (math.ceil(k/block)*math.ceil(p/block),math.ceil(m/block)*math.ceil(p/block)))
                            records.append(dict(base,implementation='parallel',block=block,threads=threads,
                                                schedule=schedule,residual=r,first_tiles=t1,second_tiles=t2))
            # A/B/C corruption is isolated: output sentinel must survive every failure.
            good=[encode(x) for x in matrices((2,3,4,2),'integer',3032)]
            def reset():
                for path,data in zip(paths,good): path.write_bytes(data)
                paths[3].write_bytes(b'preserve-existing-output')
            for index in range(3):
                for name,offset,width,val in [('magic',0,1,0),('version',8,4,2),('flags_zero',12,4,0),
                     ('flags_reserved',12,4,3),('rows_zero',16,8,0),('cols_zero',24,8,0),('overflow',16,8,2**64-1),
                     ('checksum',32,1,None),('payload_bit',40,1,None),('short_header',0,0,0),
                     ('truncated_payload',0,0,0),('extra_bytes',0,0,0)]:
                    reset(); data=bytearray(good[index])
                    if name=='short_header': data=data[:20]
                    elif name=='truncated_payload': data=data[:-1]
                    elif name=='extra_bytes': data+=b'x'
                    elif val is None: data[offset]^=1
                    else: data[offset:offset+width]=val.to_bytes(width,'little')
                    paths[index].write_bytes(data)
                    context=dict(case='O_'+name,input='ABC'[index])
                    r=invoke(cli(),1); assert r.stderr and 'VERIFY_OK' not in r.stdout
                    assert paths[3].read_bytes()==b'preserve-existing-output'
                    records.append(context.copy())
            for name,replacements in [('AB',{0:[[1,2]]}),('BC',{2:[[1,2]]}),('both',{1:[[1]]})]:
                reset()
                for index,a in replacements.items(): paths[index].write_bytes(encode(a))
                context=dict(case='N_'+name); r=invoke(cli(),1)
                assert 'incompatible chain' in r.stderr and paths[3].read_bytes()==b'preserve-existing-output'
                records.append(context.copy())
        except Exception as e:
            fail=args.report.parent/'failure'
            if fail.exists(): shutil.rmtree(fail)
            shutil.copytree(root,fail)
            context.update(error=str(e),replay_command=[x.replace(str(root),str(fail.resolve())) for x in command],
                           env_overrides={k:env[k] for k in ['OMP_NUM_THREADS','OMP_DYNAMIC','OMP_SCHEDULE']})
            (fail/'case.json').write_text(json.dumps(context,indent=2))
            raise RuntimeError(f'{e}; reproduction: {fail}/case.json') from e
    summary={'profile':args.profile,'case_filter':args.case,'checks':len(records),'passed':True,
             'max_independent_residual':max((r.get('residual',0) for r in records),default=0),
             'case_counts':{c:sum(r['case']==c for r in records) for c in sorted(set(r['case'] for r in records))},
             'records':records}
    args.report.write_text(json.dumps(summary,indent=2)+'\n')
    print(f'PASS: {len(records)} named correctness cases ({args.profile}); independent max residual={summary["max_independent_residual"]:.3g}; {args.report}')

if __name__=='__main__': main()
