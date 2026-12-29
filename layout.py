from transforms import *
import random,zlib,time,sys
import zopfli.gzip as zp
def proxy(s):
    # changing the inference code, never scoring the test set
    u=s[980:]
    z=zlib.compressobj(9,8,-15,4)
    return len(z.compress(u)+z.flush())
def run(seed):
    start=time.monotonic()
    rng=random.Random(seed)
    active=[]
    seen=set()
    for i in range(50000):
        if not active or rng.random()<.10:
            m=[rng.randrange(q) for q in LENGTHS]
        else:
            m=list(active[int(rng.random()**2*len(active))][2])
            for _ in range(rng.randint(1,6)):
                j=rng.randrange(len(m));m[j]=rng.randrange(LENGTHS[j])
        s=gen(m)
        if s in seen:continue
        seen.add(s)
        active.append((proxy(s),rng.random(),m))
        if len(active)>180:active=sorted(active)[:70]
    best=10**5
    for i,(p,_,m) in enumerate(sorted(active)[:44]):
        s=gen(m)
        raw=zp.compress(s,numiterations=24)
        if len(raw)<best:
            best=len(raw)
            print(seed,i,p,best,m,round(time.monotonic()-start,1),flush=True)
            (WORK/f'layout{seed}.gz').write_bytes(raw)
            (WORK/f'layout{seed}.txt').write_text(str(m))
if __name__=='__main__':run(int(sys.argv[1]))
