# MNIST in 649 bytes

[All entries](../../README.md) · [Compression scripts](build/) · [Evaluation scripts](eval/) · [Results](results/)

[**digit.py.gz**](digit.py.gz) contains the entire PyTorch program, including the weights. On the 10,000 MNIST test images it gives **9,901 correct answers (99.01%)** and 0 invalid answers.

This is a lossless repack of [immanuelstarlinger's 694-byte entry](https://github.com/paperpaper886/mnist-byte-golf-bench/issues/7). It saves 45 bytes (6.48%) and produces exactly the same 10,000 test answers. The score is just one correct answer above the 99% threshold.

| File | Size | SHA-256 |
| --- | ---: | --- |
| [Competition entry](digit.py.gz) | 649 bytes | `8bdefc34d584567e19d1c927888aed388850c01e65fce69faa51edd7cf8aa121` |
| [Test predictions](results/digit.pred) | 10,000 bytes | `30d92852b8365056cbf063e1d746f6c900ce8c3a8cf296f22eee537a44f2237e` |

## Local benchmark results

The [same gzip file](https://github.com/kevinw-openai/mnist/blob/8f3fe5b5857b7270074cd69b61208b3ca2e867fc/digit.py.gz) ran once per image in a fresh namespace. The 19 sets produced 310,000 valid predictions. The count includes transformed copies of the same test images. Only the standard MNIST test column determines whether an entry reaches the 99% category.

| Images | Correct | Accuracy |
| --- | ---: | ---: |
| MNIST test | 9,901 / 10,000 | 99.010% |
| QMNIST-50k | 49,342 / 50,000 | 98.684% |
| MNIST-C, mean across 15 conditions | 109,390 / 150,000 | 72.927% |
| MNIST train | 59,331 / 60,000 | 98.885% |
| One-pixel shifts in four directions | 39,486 / 40,000 | 98.715% |

The correct counts match the [694-byte model's reported counts](https://github.com/paperpaper886/mnist-byte-golf-bench/issues/7) on every set. For the standard test set I also compared every prediction. Accuracy drops on some corrupted images, reaching 20.63% with brightness changes and 14.31% with fog. See [all counts and prediction hashes](results/all-results.json).

<details>
<summary>Results for all 15 MNIST-C conditions</summary>

| Condition | Correct | Accuracy |
| --- | ---: | ---: |
| Brightness | 2,063 / 10,000 | 20.630% |
| Canny edges | 6,656 / 10,000 | 66.560% |
| Dotted line | 9,494 / 10,000 | 94.940% |
| Fog | 1,431 / 10,000 | 14.310% |
| Glass blur | 8,161 / 10,000 | 81.610% |
| Impulse noise | 6,580 / 10,000 | 65.800% |
| Motion blur | 9,059 / 10,000 | 90.590% |
| Rotate | 9,157 / 10,000 | 91.570% |
| Scale | 9,598 / 10,000 | 95.980% |
| Shear | 9,704 / 10,000 | 97.040% |
| Shot noise | 9,452 / 10,000 | 94.520% |
| Spatter | 9,475 / 10,000 | 94.750% |
| Stripe | 3,474 / 10,000 | 34.740% |
| Translate | 7,602 / 10,000 | 76.020% |
| Zigzag | 7,484 / 10,000 | 74.840% |

</details>

## Run one image

With a 28 × 28 NumPy uint8 array named `image` (light strokes on a dark background), run the following from `entries/649-pytorch/`.

```python
import gzip
scope = {"X": image}
with gzip.open("digit.py.gz", "rb") as f:
    exec(f.read(), scope)
print(int(scope["p"]))
```

The [uncompressed source](digit.py) is 1,498 bytes. The program uses only its own constants and PyTorch to classify a single image. None of the other files in this directory are needed for inference.

## What fits in the file

The network reuses a small set of parameters many times. It rolls the input by every combination of horizontal and vertical offsets from −2 to +2 pixels. For each of the 25 views, eight 3 × 3 filters extract features. A shared convolution with a residual connection runs four times, with max pooling after the second and fourth steps. Average pooling produces six numbers per channel. Adding the 48 features across views and applying a 10 × 48 matrix gives one score per digit.

| Stored parameters | Integers |
| --- | ---: |
| First convolution and biases | 72 + 8 |
| Two factors for the shared convolution and its biases | 192 + 216 + 8 |
| Output matrix | 480 |
| **Total** | **976** |

The shared convolution reconstructs 576 kernel values from 408 integers. Processing 25 views costs more compute, but each view uses the same weights. The benchmark scores the size of the file and the correctness of its answers.

**Training-set comparison.** After freezing the file, I compared the 25 views with a single centered view on all 60,000 training images. The only change in a separate copy of the source was replacing `a=-2,-1,0,1,2` with `a=0,`. The centered view got 59,059 right. The 25 views corrected 423 errors and introduced 151, for a net gain of 272 correct answers (0.45 percentage points). This comparison measures the effect on training images only. It played no role in selecting the submission.

## Reproduce the result

The local check used Python 3.12.14 on Linux x86-64 with PyTorch 2.8.0+cpu, NumPy 2.3.5 and four CPU workers. Start in the repository root with a fresh Python 3.12 environment. All later commands assume you are in the entry directory.

```sh
cd entries/649-pytorch
python -m pip install -r requirements.txt
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0
python build/reproduce.py
python eval/verify.py --workers 4
python eval/benchmark.py
```

- [reproduce.py](build/reproduce.py) rebuilds the gzip file from the [694-byte original](upstream/mnist694.py.gz) and checks every byte. It uses the saved layout and repeats the integer search. No images or labels are needed.
- [verify.py](eval/verify.py) runs the program once per image in a fresh namespace and compares the result with [result.json](results/result.json). It fetches standard MNIST files into `data/` and checks their hashes. Use `python eval/verify.py --audit` to score the saved predictions alone.
- [benchmark.py](eval/benchmark.py) downloads the [benchmark's pinned runner](https://github.com/paperpaper886/mnist-byte-golf-bench/blob/c3ba9f390b811a86a77c479929c320d5ca96d34e/auto/answers.py), verifies its hash, runs the test split and compares every answer with [digit.pred](results/digit.pred). That file contains one byte per prediction in dataset order.
- For a check of intermediate tensors, run `python eval/verify.py --audit --fetch-train` followed by `python build/compare.py 512`. This compares both programs on a fixed random sample of 512 training images. The convolution kernels, pooled features, logits and predictions all matched.
- [full_benchmark.py](eval/full_benchmark.py) uses the pinned dataset preparation and inference scripts for all 19 sets. Run `python eval/full_benchmark.py --workers 4` to download about 250 MB and compare all counts and prediction hashes. This takes longer than the test-only run.

## How the compression works

The [MNIST byte golf bench](https://github.com/paperpaper886/mnist-byte-golf-bench) counts the entire gzip file. Source length can increase while the entry shrinks. Run `python build/sizes.py` to reproduce these measurements without downloading any images.

| Step | Python bytes | Gzip bytes | Change in gzip bytes |
| --- | ---: | ---: | ---: |
| Published upstream file | 1,404 | 694 | |
| Recompress unchanged source with Zopfli | 1,404 | 698 | +4 |
| Move the weights to the front | 1,408 | 677 | −21 |
| Change the code layout and unroll convolutions | 1,498 | 659 | −18 |
| Use three DEFLATE blocks | 1,498 | 652 | −7 |
| Recode the kernel factors | 1,498 | **649** | −3 |

Each change is measured relative to the previous row. The net saving is **45 bytes**. The last step shortens the integer data block from 3,021 to 2,995 bits. The effect of each step depends on its position in this sequence.

1. Keep the same 25 input shifts and order of accumulation. Move all 976 stored integers to the beginning and unroll repeated convolutions. The source grows, but its repeated expressions compress well. [layout.py](build/layout.py) and [tune.py](build/tune.py) explore layouts and variable names.
2. Each shared kernel comes from a matrix product. Change the sign of a column of the first factor and the corresponding row of the second, or apply an integer column addition with the inverse row operation. [factors.py](build/factors.py) searches for shorter encodings while preserving the products. The transformation changes 249 stored integers. All 576 product elements and the other four parameter groups are identical.
3. [pack.py](build/pack.py) writes one standard gzip member with three DEFLATE blocks. A fixed code handles the prefix, a small dynamic Huffman table handles the integer data, and Zopfli compresses the remaining source. An ordinary gzip decoder suffices.

For example, take the shared convolution weight at zero-based index `[2, 0, 0, 2]`. The two versions store different factors for the same dot product.

```text
694 bytes    (−1 × 4) + (−1 × 3) + (2 × −2) =  −4 − 3 − 4 = −11
649 bytes    (−3 × 4) + ( 1 × −3) + (2 × 2) = −12 − 3 + 4 = −11
```

Both divide by 24 to get the same weight. [compare.py](build/compare.py) checks the full product and the remaining parameters before it runs any images.

## Provenance and test-set use

This work was done with Codex. It builds on [immanuelstarlinger/mnist-694](https://github.com/immanuelstarlinger/mnist-694/tree/4367acbb1de727dd578cd622eea849167195cd3e) and [Joe Philleo's Philleo-993](https://github.com/jphilleo/mnist-golf-1000). The original [MIT license](../../LICENSE) is included.

The upstream author [reports](https://github.com/paperpaper886/mnist-byte-golf-bench/issues/7) fitting weights on 50,000 training images, using the other 10,000 training images for validation, and comparing 15 variants on the official test set. That selection affects the inherited score.

Here, no weights were fitted. The local search used compressed size and exact equivalence checks. A single program was [frozen by SHA-256](frozen.json) before local test inference. All test-set reruns used that same file. The freeze commit in [result.json](results/result.json) refers to the local experiment history. The [upstream predictions](https://github.com/immanuelstarlinger/mnist-694/blob/4367acbb1de727dd578cd622eea849167195cd3e/mnist694.pred) were used only to check agreement after inference.
