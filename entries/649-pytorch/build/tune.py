"""Pick the equivalent source with the shortest compressed code after the data."""
import random,sys,re,ast
from transforms import *
import zopfli.gzip as zp

def compact(src,it=4):
    return zp.compress(src,numiterations=it,blocksplitting=False)[10:-8]

def rename(src,key):
    # Reuse letters that also occur in library identifiers.
    return re.sub(rb'\b[a-z]\b',lambda m:key.get(m[0],m[0]),src)

def run(seed,steps):
    rng=random.Random(seed)
    m=[0,3,0,2,2,1,3,1,2,1,1,0,2,2,1,0,3,2,2,0,1,0,0]
    names=b'wbeucvria'
    pool=b'adefilmnorstuwx' # p and j stay fixed
    mapping={bytes([a]):bytes([a]) for a in names}
    active=[(999,1.,m,mapping)]
    seen=set()
    best=999
    for i in range(steps):
        _,_,m0,h0=rng.choice(active[:rng.randint(1,18)])
        m=m0.copy();h=h0.copy()
        for _ in range(rng.randint(1,4)):
            if rng.random()<.58:
                a=bytes([rng.choice(names)])
                b=bytes([rng.choice(pool)])
                for other in h:
                    if h[other]==b:
                        h[other]=h[a];break
                h[a]=b
            else:
                j=rng.choice((4,5,6,7,8,9,10,12,13,14,15,16,17,18,20,21))
                m[j]=rng.randrange(LENGTHS[j])
        # a can coincide with any name assigned inside the inference loop.
        # x in the byte literal must be the same as in [*x].
        if len(set(h.values()))!=len(h) or b'x' in h.values() or h[b'i']==b'i' and m[21]!=0:continue
        if m[4] in [1,3]:continue
        raw=gen(m)[:981]+rename(gen(m)[981:],h)
        if raw in seen:continue
        seen.add(raw)
        sz=len(compact(raw[980:]))
        obj=sz+rng.random()*.2
        active=sorted(active+[(obj,rng.random(),m,h)])[:32]
        if sz<best:
            best=sz
            print(seed,i,sz,len(raw),m,h,flush=True)
            (WORK/f'tune{seed}.py').write_bytes(raw)
if __name__=='__main__':run(int(sys.argv[1]),int(sys.argv[2]))
