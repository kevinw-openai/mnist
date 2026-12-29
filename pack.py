"""Pack three DEFLATE blocks into one portable gzip member.

The first four bytes require a fixed tree, the next 976 are best encoded as
literals with a tiny alphabet. The rest uses standard Zopfli LZ77 compression.
"""
from collections import Counter
from heapq import heapify,heappop,heappush
from struct import pack
import gzip,zlib
from pathlib import Path
import zopfli.gzip as zp

def tree(freq):
    q=[(v,(k,)) for k,v in freq.items() if v]
    heapify(q)
    length={k:0 for _,items in q for k in items}
    while len(q)>1:
        w,a=heappop(q)
        v,b=heappop(q)
        for k in a+b:length[k]+=1
        heappush(q,(w+v,a+b))
    return length

def canonical(lengths):
    code={}
    prev=val=0
    for width,s in sorted((v,k) for k,v in lengths.items() if v):
        val<<=width-prev
        code[s]=format(val,'0%db'%width)
        val+=1
        prev=width
    return code

def le(n,k):return format(n,'0%db'%k)[::-1]
def fixed(data):
    return '010'+''.join(format(48+x,'08b') for x in data)+'0000000'

def literal_block(data):
    assert min(data)>=48 and max(data)<=60
    lens=tree(Counter([*data,256]))
    assert max(lens.values())<=15
    # A single-bit distance code is required even with no matches.
    # Length-18 repeat codes describe the three runs of unused literal symbols.
    lo,hi=min(data),max(data)
    items=[(18,lo)]+[(lens.get(x,0),0) for x in range(lo,hi+1)]+[(18,138),(18,117-hi),(lens[256],0),(1,0)]
    cl=tree(Counter(k for k,r in items))
    order=(16,17,18,0,8,7,9,6,10,5,11,4,12,3,13,2,14,1)
    assert max(cl.values())<=7
    header='001'+le(0,5)+le(0,5)+le(len(order)-4,4)+''.join(le(cl.get(k,0),3) for k in order)
    huff=canonical(cl)
    header+=''.join(huff[k]+(le(r-11,7) if r else '') for k,r in items)
    codes=canonical(lens)
    return header+''.join(codes[v] for v in data)+codes[256]

def build(source,it=24,verbose=False):
    assert source[:4]==b"x=b'" and source[980:981]==b"'"
    head=fixed(source[:4])
    weights=literal_block(source[4:980])
    tail=zp.compress(source[980:],numiterations=it,blocksplitting=False)[10:-8]
    bits=head+weights+''.join(le(x,8) for x in tail)
    raw=int(bits[::-1],2).to_bytes((len(bits)+7)//8,'little')
    stream=zlib.decompressobj(-15)
    assert stream.decompress(raw)==source and stream.eof
    if stream.unused_data:raw=raw[:-len(stream.unused_data)]
    gz=bytes.fromhex('1f8b0800000000000203')+raw+pack('<II',zlib.crc32(source),len(source))
    assert gzip.decompress(gz)==source
    if verbose:print('bits',len(head),len(weights),len(tail)*8,'bytes',len(gz))
    return gz
if __name__=='__main__':
    import sys
    data=build(Path(sys.argv[1]).read_bytes(),int(sys.argv[3]) if len(sys.argv)>3 else 24,True)
    Path(sys.argv[2]).write_bytes(data)
