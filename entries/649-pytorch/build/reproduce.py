"""Build the frozen candidate from MIT-licensed public parameters. No MNIST required."""
from factors import search,same
from transforms import gen,WEIGHTS,ROOT
from pack import build
from hashlib import sha256
from tune import rename
import sys

def source(weights):
    same(weights)
    # Layout and letter assignment selected by size, without any predictions.
    layout=[0,3,0,2,2,1,3,1,2,1,1,0,2,0,1,1,3,2,2,0,1,1,0]
    names=dict(zip(b'wbeucvria',b'oltrwnaum'))
    names={bytes([k]):bytes([v]) for k,v in names.items()}
    template=gen(layout)
    src=template[:981]+rename(template[981:],names)
    return src.replace(WEIGHTS,weights)

def main():
    src=source(search())
    raw=build(src,24,True)
    print(len(raw),sha256(raw).hexdigest())
    if '--create' in sys.argv:
        with (ROOT/'digit.py.gz').open('xb') as f:f.write(raw)
        (ROOT/'digit.py').write_bytes(src)
    else:
        assert src==(ROOT/'digit.py').read_bytes()
        assert raw==(ROOT/'digit.py.gz').read_bytes()
        print('Byte-for-byte match.')
if __name__=='__main__':main()
