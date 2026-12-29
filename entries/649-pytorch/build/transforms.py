"""Generate inference programs with the same parameters and order of computation."""
from pathlib import Path
from hashlib import sha256
import gzip
ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'work'
WORK.mkdir(exist_ok=True)
BASE=ROOT/'upstream'/'mnist694.py.gz'
DIGEST='7854bebee91138b4c85676446fe06b018ea0a41c85eea76f53d0a9aba57b9253'
assert sha256(BASE.read_bytes()).hexdigest()==DIGEST
SOURCE=gzip.decompress(BASE.read_bytes())
WEIGHTS=SOURCE.split(b"'")[1]
assert len(WEIGHTS)==976
SIZES=[72,8,480,192,8,216]
LENGTHS=[2,4,3,3,4,5,4,3,4,3,3,4,4,3,2,3,4,4,3,2,3,2,2]
def gen(m):
    opts=iter(m)
    def pick(*items):return items[next(opts)]
    data=pick('x','w')
    y=pick('y','p','u','v')
    rng=pick('r','u','v')
    k=pick('k','b1','u' if y!='u' and rng!='u' else 'k')
    x=pick('x','t','a','v' if 'v' not in [rng,y] else 'x')
    if y==rng: rng='r'
    shifts=pick('range(-2,3)','-2,-1,0,1,2','(-2,-1,0,1,2)','[-2,-1,0,1,2]','-2,-1,0,1,2,')
    sep=pick('\n',';',';','\n')
    uv=pick('8,8,3','8,-1,3','8,8,-1')
    vv=pick('8,3,9','8,3,-1','8,-1,9','-1,3,9')
    kv=pick('8,8,3,3','8,-1,3,3','-1,8,3,3')
    wv=pick('8,1,3,3','8,-1,3,3','-1,1,3,3')
    img=pick('Tensor(X)','Tensor(X)','Tensor(X)','Tensor(X)')
    dim=pick('[None]','.view(1,28,28)','.view(1,-1,28)','.view(1,28,-1)')
    img+=pick('.roll((i,j),(0,1))','.roll(i,0).roll(j,1)','.roll(j,1).roll(i,0)')+dim
    yinit=pick(f'{y}=0{sep}{rng}={shifts}',f'{rng}={shifts}{sep}{y}=0')
    loop=pick('0,0','1,1','1,2')
    body=next(opts)
    ev=pick('10,48','-1,48','10,-1','-1,48')
    view=pick('1,48','-1,48','1,-1')
    style=next(opts)
    plus=pick(f'{y}={y}+',f'{y}+=',f'{y}={y}+')
    v=pick('j','i1')
    string=pick("'",'"')
    s=f"{data}=b{string}{WEIGHTS.decode()}{string}\nfrom torch.nn.functional import*\n"
    s+=f'w,b,e,u,c,v=(Tensor([*{data}])-54).split([72,8,480,192,8,216]){sep}'
    s+=f'{k}=(u.view({uv})@v.view({vv})).view({kv})/24{sep}{yinit}\n'
    s+=f'for i in {rng}:\n for j in {rng}:\n  {x}=conv2d({img}/255,w.view({wv}),b/4,1,1).relu()\n'
    layer=f'({x}+conv2d({x},{k},c/2,1,1)).relu()'
    block=f'{x}={layer};{x}=max_pool2d({layer},2)'
    if body==0:s+=f'  for {v} in {loop}:\n   for {v} in {loop}:{x}={layer}\n   {x}=max_pool2d({x},2)\n'
    if body==1:s+=f'  for {v} in {loop}:'+block+'\n'
    if body==2:s+=f'  {block}\n  {block}\n'
    if body==3:s+=(f'  {x}={layer}\n  {x}=max_pool2d({layer},2)\n')*2
    s+=f'  {plus}avg_pool2d({x},(3,4),(2,3)).view({view})\n'
    s+=f'p=({y}@e.view({ev}).T).argmax()' if style==0 else f'p=(e.view({ev})@{y}.T).argmax()'
    return s.encode('ascii')
