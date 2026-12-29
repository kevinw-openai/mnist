"""Show the size after each change. No datasets or model inference are needed."""
import gzip

import zopfli.gzip

from pack import build, literal_block
from reproduce import source
from transforms import BASE, ROOT, SOURCE, WEIGHTS


def recompress(src):
    return zopfli.gzip.compress(src, numiterations=24)


def measurements():
    # The original byte literal is inline in Tensor([*b'...']).
    before, weights, after = SOURCE.split(b"'")
    assert before.endswith(b"[*b") and weights == WEIGHTS
    moved = b"x=b'" + weights + b"'\n" + before[:-1] + b"x" + after
    layout = source(WEIGHTS)
    final = (ROOT / "digit.py").read_bytes()
    assert source(final[4:980]) == final
    assert build(final, 24) == (ROOT / "digit.py.gz").read_bytes()
    return [
        ("Published 694-byte file", SOURCE, BASE.read_bytes()),
        ("Unmodified source with Zopfli", SOURCE, recompress(SOURCE)),
        ("Move weights to the front", moved, recompress(moved)),
        ("Change code layout and unroll convolutions", layout, recompress(layout)),
        ("Use three DEFLATE blocks", layout, build(layout, 24)),
        ("Recode the kernel factors", final, build(final, 24)),
    ]


if __name__ == "__main__":
    print(f"{'Step':45} {'Source':>6} {'Gzip':>6} {'Change':>7}")
    previous = None
    for label, src, raw in measurements():
        assert gzip.decompress(raw) == src
        compile(src, "model", "exec")
        delta = "" if previous is None else f"{len(raw) - previous:+d}"
        print(f"{label:45} {len(src):6d} {len(raw):6d} {delta:>7}")
        previous = len(raw)
    original_bits = len(literal_block(WEIGHTS))
    recoded_bits = len(literal_block((ROOT / "digit.py").read_bytes()[4:980]))
    print(f"Integer data block went from {original_bits} to {recoded_bits} bits.")
