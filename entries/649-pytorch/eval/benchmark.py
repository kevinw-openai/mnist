"""Reproduce the official bench runner locally with the frozen submission."""
import os, subprocess, sys, tempfile, urllib.request
from pathlib import Path
from verify import ROOT, RESULTS, META, checked, data, check, digest

if __name__=='__main__':
    checked()
    repo,path=META['runner'].split('@')
    url='https://raw.githubusercontent.com/'+repo+'/'+path
    src=urllib.request.urlopen(url,timeout=60).read()
    if digest(src)!=META['runner_sha256']:
        raise SystemExit('The evaluation script differs from the pinned version.')
    with tempfile.TemporaryDirectory() as folder:
        d=Path(folder)
        (d/'answers.py').write_bytes(src)
        (d/'images').mkdir()
        (d/'predictions').mkdir()
        (d/'images'/'test').write_bytes(data('t10k-images-idx3-ubyte.gz')[16:])
        subprocess.run([sys.executable,str(d/'answers.py'),str(ROOT/META['program']),
                        'python',str(d/'images'),str(d/'predictions'),'test'],
                       env=dict(os.environ, WORKERS='4'),check=True)
        pred=(d/'predictions'/'test').read_bytes()
        check(pred)
        if pred!=(RESULTS/'digit.pred').read_bytes():
            raise SystemExit('Predictions differ from the recorded result.')
