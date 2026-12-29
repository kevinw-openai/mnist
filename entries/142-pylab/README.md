# MNIST in 142 bytes

[All entries](../../README.md) · [Program](digit.py) · [Frozen parameters](frozen.json) · [Results](results/all-results.json) · [Test predictions](results/digit.pred)

The complete file scored **9,500/10,000** with zero invalid outputs. That is one byte shorter and 31 fewer correct predictions than the benchmark's 143-byte PyLab leader, ajanraj25. Size determines rank after reaching 95%.

## Where the byte went

The 143-byte template has 89 bytes of code and 54 weight bytes. The shorter program adds the four characters `[5:]` after `.flat` and trains on the remaining 49 features. The result costs **93 + 49 = 142 bytes**.

Two gradient operations create six derivative planes. Multiplication by the input image and an inverse real Fourier transform give the feature array. A 3 × 3 crop across six planes gives 54 numbers. Each of the 49 stored bytes generates ten coefficients via powers 11 through 20 with signed 64-bit integer wraparound. The digit with the lowest weighted sum wins.

## Reproduce the score

From this directory, use 64-bit Python 3.12 and run

```sh
python -m pip install -r requirements.txt
python eval/verify.py
```

The verifier downloads the two MNIST test files and checks every prediction. The raw program contains control characters and has no final newline. Matplotlib supplies the PyLab namespace. A local NumPy cross-check using `fft.irfftn` reproduced all 310,000 predictions across the 19 evaluation sets.

## Training

Fitting used the first 50,000 MNIST training images. Selection combined accuracy on those images (35%), the remaining 10,000 training images (35%) and four augmented copies of the fitting set (30%). We froze the program before scoring it on MNIST test.

Built on [Miles Cranmer](https://x.com/MilesCranmer/status/2137236204248764563), [Solstice Emporium](https://x.com/SolsticeEm73365/status/2137307196853739661), [AjanRaj](https://github.com/ajanraj/mnist) and [Kane1440](https://github.com/Kane1440/ByteDigits). We used AjanRaj's block search kernel and public starting weights. Some upstream authors report comparing finalists on the public test set.
