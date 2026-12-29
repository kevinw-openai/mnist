# MNIST byte golf

Tiny digit classifiers for the [MNIST byte golf bench](https://paperpaper886.github.io/mnist-byte-golf-bench/). File sizes include code and weights.

## Local results

<!-- entries:start -->

| Entry | Bytes | MNIST test | QMNIST | MNIST-C | Program | Reports |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| [142-pylab](entries/142-pylab/) | 142 | [95.00%](entries/142-pylab/results/result.json) | 93.912% | 70.932% | [digit.py](entries/142-pylab/digit.py) | [Results](entries/142-pylab/results/) |
| [649-pytorch](entries/649-pytorch/) | 649 | [99.01%](entries/649-pytorch/results/result.json) | 98.684% | 72.927% | [digit.py.gz](entries/649-pytorch/digit.py.gz) | [Results](entries/649-pytorch/results/) |

<!-- entries:end -->

The [649-byte PyTorch version](entries/649-pytorch/README.md#how-the-compression-works) saves **45 bytes** over the [694-byte model](https://github.com/paperpaper886/mnist-byte-golf-bench/issues/7) and matches all 10,000 of its MNIST test predictions.
