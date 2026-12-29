"""Check the entire classifier algebra and compare intermediate tensors on training images."""
import gzip,sys,torch
from factors import *
torch.set_num_threads(1)
model=ROOT/'digit.py.gz'
src=gzip.decompress(model.read_bytes())
assert src==(ROOT/'digit.py').read_bytes()
assert src[:4]==b"x=b'" and src[980:981]==b"'"
same(src[4:980])
print('Both sets of integer factors generate identical convolution kernels.')
images=(ROOT/'data/train-images-idx3-ubyte.gz').read_bytes()
assert sha256(images).hexdigest()=='440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609'
x=np.frombuffer(gzip.decompress(images),'u1',offset=16).reshape(-1,28,28)
def inspect(source):
    data=source.rsplit(b'.argmax()',1)[0].replace(b'\np=',b'\nlogits=')
    return compile(data+b'\np=logits.argmax()','inspect','exec')
a,b=map(inspect,[SOURCE,src])
rng=np.random.default_rng(20261229)
indices=rng.choice(len(x),int(sys.argv[1]) if len(sys.argv)>1 else 128,replace=False)
for i in indices:
    old={'X':x[i].copy()};new={'X':x[i].copy()}
    exec(a,old);exec(b,new)
    for key,rep in [('w','o'),('b','l'),('k','r'),('c','w'),('y','n'),('e','t'),('logits','logits'),('p','p')]:
        assert torch.equal(old[key],new[rep]),(i,key)
print('Exact agreement on filters, pooled features, logits and answers for',len(indices),'training images.')
