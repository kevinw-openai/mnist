# MNIST byte golf

How small can a program get while still reading handwritten digits? Each [entry](entries/) includes its weights in the measured file. The [benchmark](https://paperpaper886.github.io/mnist-byte-golf-bench/) ranks programs that reach 95% on the 10,000 MNIST test images, with a separate 99% category.

## Local results

<!-- entries:start -->

| Entry | Bytes | MNIST test | QMNIST | MNIST-C | Program | Reports |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| [649-pytorch](entries/649-pytorch/) | 649 | [99.01%](entries/649-pytorch/results/result.json) | 98.684% | 72.927% | [digit.py.gz](entries/649-pytorch/digit.py.gz) | [Results](entries/649-pytorch/results/) |

<!-- entries:end -->

Open an entry for its method, dependencies, training history and reproduction steps. The table lists local measurements in order of file size. QMNIST and MNIST-C measure generalization and do not affect the ranking.

### Inside the 649-byte program

The [PyTorch entry](entries/649-pytorch/) saves 45 bytes by repacking the [694-byte model](https://github.com/paperpaper886/mnist-byte-golf-bench/issues/7). It gives the same answer on every MNIST test image. See the [compression steps](entries/649-pytorch/README.md#how-the-compression-works), [scores on 19 sets](entries/649-pytorch/results/all-results.json) and [upstream test-set use](entries/649-pytorch/README.md#provenance-and-test-set-use).

To check its saved predictions, run this from the repository root with Python 3.12. The first run downloads the MNIST test labels. [Full inference](entries/649-pytorch/README.md#reproduce-the-result) also runs on CPU.

```sh
python entries/649-pytorch/eval/verify.py --audit
```

## Add a result

Keep each frozen program in its own `entries/<bytes>-<runtime>[-variant]/` directory. The [entry tool](tools/entries.py) uses only the Python standard library. For example, with a new program stored outside this repository, run

```sh
python tools/entries.py new ../digit.py.gz pytorch
```

This copies the file, measures its size and SHA-256, and creates a README from the [template](tools/entry.md.in) along with an empty score record. The tool refuses to overwrite an existing directory. For another program of the same size and runtime, use a label such as `pytorch-v2` or `pytorch-int8`.

```text
entries/<bytes>-<runtime>[-variant]/
├── README.md          Method, setup, reproduction and credits
├── digit.py.gz        Measured program (the original filename is kept)
├── frozen.json        Filename, byte count and SHA-256 before testing
├── build/             Source generation, training or compression scripts
├── eval/              Scripts to reproduce the scores
├── results/           result.json, predictions and optional external scores
└── upstream/          Original files when adapting an existing entry
```

1. Add the source, dependencies and scripts for this entry. Record how the weights were selected. Use the MNIST training split for model selection and freeze the program before testing.
2. Run the evaluation, then fill in `test.correct` and `test.invalid` in `results/result.json`. Drafts with both values set to `null` stay out of the table. If you include `test.predictions_sha256`, save one byte per test image in `results/digit.pred`. See the [test record](entries/649-pytorch/results/result.json) and [optional external results](entries/649-pytorch/results/all-results.json) for the file formats.
3. Run the following commands and commit the new directory with the updated root README. Use a link pinned to that commit when submitting the program.

```sh
python tools/entries.py index
python tools/entries.py check
```

`index` refreshes only the table above. `check` verifies file sizes, hashes, score records and the table without running any model. Datasets and scratch files under `data/` and `work/` stay local.
