"""Lossless recoding of small integer factors, independent of any image."""
from transforms import *
from pack import *
from itertools import product
import numpy as np
def split(data):
    a=np.frombuffer(data,np.uint8).astype(np.int32)-54
    assert len(a)==976
    w,b,e,u,c,v=np.split(a,np.cumsum(SIZES[:-1]))
    return w,b,e,u.reshape(8,8,3),c,v.reshape(8,3,9)
def same(data):
    w,b,e,u,c,v=split(data)
    W,B,E,U,C,V=split(WEIGHTS)
    assert all(np.array_equal(a,h) for a,h in zip((w,b,e,c,u@v),(W,B,E,C,U@V)))
def join(weights):
    z=np.concatenate([a.ravel() for a in weights])+54
    assert z.min()>=48 and z.max()<=60
    return z.astype('u1').tobytes()

def search(mode="deflate"):
    parts=split(WEIGHTS)
    w,b,e,u,c,v=parts
    orig=u@v
    # For each input channel, consider sign flips and reversible integer row additions.
    def cost(data):
        f=np.bincount(np.frombuffer(data,'u1')-48,minlength=13)
        q=f[f>0]
        if mode=="entropy":return -q@np.log2(q/976.)
        lens=tree({**{i+48:int(v) for i,v in enumerate(f)},256:1})
        lo,hi=min(data),max(data)
        cl=Counter([18,18,18,1,lens[256]]+[lens.get(x,0) for x in range(lo,hi+1)])
        enc=tree(cl)
        return 92+sum(v*enc[k] for k,v in cl.items())+sum(v*lens.get(i+48,0) for i,v in enumerate(f))+lens[256]
    rng=np.random.default_rng(784)
    incumbent=cost(WEIGHTS)
    best=WEIGHTS
    for step in range(60):
        w,b,e,u,c,v=parts=split(WEIGHTS if step<40 else best)
        if step<40:
            signs=rng.choice([-1,1],size=(8,3))
            u*=signs[:,None,:]
            v*=signs[:,:,None]
        val=cost(join(parts))
        for sweep in range(12):
            improved=False
            for k in rng.permutation(8):
                U,V=u[k].copy(),v[k].copy()
                pairs=[(i,i,-1) for i in range(3)]
                if step>=16:pairs.extend((i,j,s) for i,j,s in product(range(3),range(3),(-1,1)) if i!=j)
                for i,j,s in pairs:
                    L,R=U.copy(),V.copy()
                    if i==j:
                        L[:,i]*=-1;R[i]*=-1
                    else:
                        L[:,i]+=s*U[:,j];R[j]-=s*V[i]
                    if max(abs(L).max(),abs(R).max())>6:continue
                    oldU,oldV=u[k].copy(),v[k].copy()
                    u[k],v[k]=L,R
                    z=join(parts)
                    q=cost(z)
                    if q<val-1e-9:
                        improved=True;val=q
                    else:u[k],v[k]=oldU,oldV
            if not improved:break
        out=join(parts)
        same(out)
        if val<incumbent:
            incumbent=val;best=out
            print(step,mode,val/8,'counts',sorted(Counter(out).items()),flush=True)
    return best
if __name__=='__main__':
    out=search()
    (WORK/'optimized.bin').write_bytes(out)
    print('changes',sum(a!=b for a,b in zip(out,WEIGHTS)))
