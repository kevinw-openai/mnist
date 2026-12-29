# MNIST in 649 bytes

[**digit.py.gz**](digit.py.gz) contains the entire PyTorch program, including the weights. On the 10,000 MNIST test images it gives **9,901 correct answers (99.01%)** and 0 invalid answers.

This is a lossless repack of [immanuelstarlinger's 694-byte entry](https://github.com/paperpaper886/mnist-byte-golf-bench/issues/7). It saves 45 bytes (6.48%) and produces exactly the same 10,000 answers. The contribution is compression. The score is just one correct answer above the 99% threshold.

| File | Size | SHA-256 |
| --- | ---: | --- |
| [Competition entry](digit.py.gz) | 649 bytes | `8bdefc34d584567e19d1c927888aed388850c01e65fce69faa51edd7cf8aa121` |
| [Test predictions](digit.pred) | 10,000 bytes | `30d92852b8365056cbf063e1d746f6c900ce8c3a8cf296f22eee537a44f2237e` |

## Run one image

With a 28 × 28 NumPy uint8 array named `image` (light strokes on a dark background), run the following from this directory.

```python
import gzip
scope = {"X": image}
with gzip.open("digit.py.gz", "rb") as f:
    exec(f.read(), scope)
print(int(scope["p"]))
```

The [uncompressed source](digit.py) is 1,498 bytes. The program uses only its own constants and PyTorch to classify a single image. None of the other files in this directory are needed for inference.

## Reproduce the result

The local check used Python 3.12.14 on Linux x86-64 with PyTorch 2.8.0+cpu, NumPy 2.3.5 and four CPU workers. From this directory, in a fresh Python 3.12 environment, run

```sh
python -m pip install -r requirements.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python reproduce.py
python verify.py --workers 4
python benchmark.py
```

- [reproduce.py](reproduce.py) rebuilds the gzip file from the [694-byte original](base/mnist694.py.gz) and checks every byte. It uses the saved layout and repeats the integer search. No images or labels are needed.
- [verify.py](verify.py) runs the program once per image in a fresh namespace and compares the result with [result.json](result.json). It fetches standard MNIST files into `data/` and checks their hashes. Use `python verify.py --audit` to score the saved predictions alone.
- [benchmark.py](benchmark.py) downloads the [benchmark's pinned runner](https://github.com/paperpaper886/mnist-byte-golf-bench/blob/c3ba9f390b811a86a77c479929c320d5ca96d34e/auto/answers.py), verifies its hash, runs the test split and compares every answer with [digit.pred](digit.pred). That file contains one byte per prediction in dataset order.
- For a check of intermediate tensors, run `python verify.py --audit --fetch-train` followed by `python compare.py 512`. This compares both programs on a fixed random sample of 512 training images. The convolution kernels, pooled features, logits and predictions all matched.

## How the compression works

1. Keep the same 25 input shifts and order of accumulation. Move all 976 stored integers to the beginning and unroll repeated convolutions. The source grows, but its repeated expressions compress well. [layout.py](layout.py) and [tune.py](tune.py) explore layouts and variable names.
2. Each shared kernel comes from a matrix product. Change the sign of a column of the first factor and the corresponding row of the second, or apply an integer column addition with the inverse row operation. [factors.py](factors.py) searches for shorter encodings while preserving the products. The transformation changes 249 stored integers. All 576 product elements and the other four parameter groups are identical.
3. [pack.py](pack.py) writes one standard gzip member with three DEFLATE blocks. A fixed code handles the prefix, a small dynamic Huffman table handles the integer data, and Zopfli compresses the remaining source. An ordinary gzip decoder suffices.

## Provenance and test-set use

This work was done with Codex. It builds on [immanuelstarlinger/mnist-694](https://github.com/immanuelstarlinger/mnist-694/tree/4367acbb1de727dd578cd622eea849167195cd3e) and [Joe Philleo's Philleo-993](https://github.com/jphilleo/mnist-golf-1000). The original [MIT license](LICENSE) is included.

The upstream author [reports](https://github.com/paperpaper886/mnist-byte-golf-bench/issues/7) fitting weights on 50,000 training images, using the other 10,000 training images for validation, and comparing 15 variants on the official test set. That selection affects the inherited score.

Here, no weights were fitted. The local search used compressed size and exact equivalence checks. A single program was [frozen by SHA-256](frozen.json) before local test inference. All reruns used that same file. The freeze commit in [result.json](result.json) refers to the local experiment history. The [upstream predictions](https://github.com/immanuelstarlinger/mnist-694/blob/4367acbb1de727dd578cd622eea849167195cd3e/mnist694.pred) were used only to check agreement after inference.
