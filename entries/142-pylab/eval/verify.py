"""Run the exact 142-byte PyLab program in a fresh namespace per image."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
HASHES = {
    "t10k-images-idx3-ubyte.gz": "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6",
    "t10k-labels-idx1-ubyte.gz": "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6",
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load(directory, name, offset):
    path = directory / name
    if path.is_file():
        data = path.read_bytes()
    else:
        with urllib.request.urlopen(DATA_URL + name, timeout=120) as response:
            data = response.read()
    if digest(data) != HASHES[name]:
        raise ValueError(f"Checksum mismatch for {name}")
    return np.frombuffer(gzip.decompress(data), dtype=np.uint8, offset=offset)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data", help="Optional local MNIST gzip directory")
    args = parser.parse_args()
    if np.dtype(int).itemsize != 8:
        raise SystemExit("64-bit NumPy is required.")
    source = (ROOT / "digit.py").read_bytes()
    report = json.loads((ROOT / "results/result.json").read_text())
    if len(source) != 142 or digest(source) != report["sha256"]:
        raise ValueError("The 142-byte entry has changed.")
    code = compile(source, "digit.py", "exec")
    images = load(args.data, "t10k-images-idx3-ubyte.gz", 16).reshape(10000, 28, 28)
    labels = load(args.data, "t10k-labels-idx1-ubyte.gz", 8)
    pred = bytearray()
    for image in images:
        scope = {"X": image.copy()}
        exec(code, scope)
        answer = int(scope["p"])
        if not 0 <= answer <= 9:
            raise ValueError("Invalid digit")
        pred.append(answer)
    if pred != (ROOT / "results/digit.pred").read_bytes() or digest(pred) != report["test"]["predictions_sha256"]:
        raise ValueError("Predictions differ from the recorded run.")
    right = sum(int(a == b) for a, b in zip(pred, labels, strict=True))
    if right != report["test"]["correct"]:
        raise ValueError("Score differs from the recorded run.")
    print(f"{len(source)} bytes | {right}/10000 | {right/100:.2f}% | 0 invalid")
    print("SHA-256", digest(source))


if __name__ == "__main__":
    main()
