"""Check generator bytes independently and verify seed reproducibility."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from test_correctness import decode

with tempfile.TemporaryDirectory(prefix='chain_generator_') as folder:
    root=Path(folder)
    for mode in ['uniform','integer','zero','identity','cancellation']:
        cmd=[sys.executable,'tools/generate_inputs.py','--m','2','--k','3','--n','4','--p','2','--seed','3032','--mode',mode]
        for name in ['first','second']:
            subprocess.run(cmd+['--output-dir',str(root/(mode+'-'+name))],check=True,capture_output=True)
        manifest=json.loads((root/(mode+'-first')/'manifest.json').read_text())
        for entry in manifest['files']:
            data=(root/(mode+'-first')/entry['file']).read_bytes()
            assert data==(root/(mode+'-second')/entry['file']).read_bytes()
            assert hashlib.sha256(data).hexdigest()==entry['sha256'] and len(data)==entry['bytes']
            a=decode(data); assert len(a)==entry['rows'] and len(a[0])==entry['cols']
            if mode=='zero': assert all(x==0 for row in a for x in row)
            if mode=='identity': assert all(x==int(i==j) for i,row in enumerate(a) for j,x in enumerate(row))
            if mode=='integer': assert all(x==int(x) and -3<=x<=3 for row in a for x in row)
            if mode=='uniform': assert all(-1<=x<=1 for row in a for x in row)
        subprocess.run(cmd+['--output-dir',str(root/(mode+'-first'))],check=True,capture_output=True)
    different=subprocess.run([sys.executable,'tools/generate_inputs.py','--mode','zero',
                              '--output-dir',str(root/'uniform-first')],capture_output=True,text=True)
    assert different.returncode!=0 and 'metadata mismatch' in different.stderr
    print('PASS: generator modes, independent format decoding, manifest hashes and seed reproducibility')
