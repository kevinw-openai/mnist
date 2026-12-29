"""Recheck the frozen local predictions, or run the submitted program on MNIST."""
import argparse, gzip, json, os, sys, hashlib, urllib.request
from pathlib import Path
from time import monotonic
from multiprocessing import get_context

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
META=json.loads((ROOT/'frozen.json').read_text())
CHECKSUMS={
    'train-images-idx3-ubyte.gz':'440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609',
    't10k-images-idx3-ubyte.gz':'8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6',
    't10k-labels-idx1-ubyte.gz':'f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6'}
BASE_PRED='30d92852b8365056cbf063e1d746f6c900ce8c3a8cf296f22eee537a44f2237e'
def digest(data):return hashlib.sha256(data).hexdigest()
def data(file):
    p=DATA/file
    if not p.exists():
        DATA.mkdir(exist_ok=True)
        body=urllib.request.urlopen('https://storage.googleapis.com/cvdf-datasets/mnist/'+file,timeout=90).read()
        if digest(body)!=CHECKSUMS[file]:raise ValueError(file)
        p.write_bytes(body)
    b=p.read_bytes()
    if digest(b)!=CHECKSUMS[file]:raise ValueError(file)
    return gzip.decompress(b)
def checked():
    raw=(ROOT/META['program']).read_bytes()
    if len(raw)!=META['bytes'] or digest(raw)!=META['sha256']:raise ValueError('Wrong gzip file')
    src=gzip.decompress(raw)
    if src!=(ROOT/'digit.py').read_bytes():raise ValueError('Source mismatch')
    return src
def init():
    global code
    import torch
    torch.set_num_threads(1)
    code=compile(checked(),'entry','exec')
def predict(batch):
    import numpy as np
    ans=bytearray()
    for x in np.frombuffer(batch,'u1').reshape(-1,28,28):
        env={'X':x.copy()}
        exec(code,env)
        p=int(env['p'])
        ans.append(p if 0<=p<=9 else 255)
    return bytes(ans)
def check(result):
    labels=data('t10k-labels-idx1-ubyte.gz')[8:]
    if len(result)!=10000 or len(labels)!=10000:raise ValueError('Wrong number of predictions or labels')
    n=sum(a==b for a,b in zip(result,labels))
    stats={'correct':n,'total':len(labels),'invalid':sum(p>9 for p in result),
           'accuracy':n/len(labels),'predictions_sha256':digest(result),
           'matches_upstream_prediction_hash':digest(result)==BASE_PRED}
    print(f"{META['bytes']} bytes | {n}/10000 | {n/100:.2f}% | invalid {stats['invalid']}")
    print("Matches public 694-byte model's prediction hash:",stats['matches_upstream_prediction_hash'])
    return stats
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--audit',action='store_true',help='Score the saved predictions without importing torch')
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--fetch-train',action='store_true',help='Fetch train images for compare.py')
    args=parser.parse_args()
    checked()
    if args.fetch_train:data('train-images-idx3-ubyte.gz')
    if args.audit:
        pred=(ROOT/'digit.pred').read_bytes()
    else:
        for envkey in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[envkey]='1'
        images=data('t10k-images-idx3-ubyte.gz')[16:]
        chunks=[images[i:i+250*784] for i in range(0,len(images),250*784)]
        start=monotonic()
        with get_context('spawn').Pool(args.workers,init) as pool:pred=b''.join(pool.map(predict,chunks))
        print('Inference time',round(monotonic()-start,2),'seconds')
    stats=check(pred)
    if (ROOT/'result.json').exists() and stats!=json.loads((ROOT/'result.json').read_text())['test']:
        raise SystemExit('Results differ from the recorded run.')
