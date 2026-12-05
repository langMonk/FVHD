# FVHD: Fast Visualization of High-Dimensional Data

FVHD embeds high-dimensional data in 2 or 3 dimensions for visualisation. It keeps only a binary nearest-neighbour graph and a few random pairs per point, and lays them out with a force-directed method in which every epoch costs O(N). It runs on the CPU, on CUDA and on Apple silicon GPUs (MPS). The method comes from the [ICCS 2020 and ICCS 2023 papers](https://github.com/langMonk/FVHD#references); the [wiki](https://github.com/langMonk/FVHD/wiki) describes how this implementation extends it.

![FVHD, UMAP and t-SNE embeddings of MNIST and EMNIST, one colour and label per class](https://raw.githubusercontent.com/langMonk/FVHD/main/benchmarks/results/fvhd-umap-tsne.png)

## Installation

FVHD needs Python 3.11 or newer.

```bash
pip install "fvhd[fast]"
```

The `fast` extra adds [Numba](https://numba.pydata.org/), for a parallel CPU kernel, and [PyNNDescent](https://github.com/lmcinnes/pynndescent), for approximate neighbour search above 100,000 points. Without it FVHD gives the same results, only more slowly on large data.

To try the development version, install from GitHub:

```bash
pip install "fvhd[fast] @ git+https://github.com/langMonk/FVHD"
```

What changed in each release is in the [release notes](https://github.com/langMonk/FVHD/releases).

To work on FVHD itself, use [uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/langMonk/FVHD && cd FVHD
uv sync --extra fast --group benchmark
uv run pytest
```

## How to use

```python
from fvhd import FVHD

embedding = FVHD().fit_transform(X)  # X: array or tensor of shape (n_samples, n_features)
```

A complete example on MNIST:

```python
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA

from fvhd import FVHD

X, y = fetch_openml("mnist_784", return_X_y=True, as_frame=False)
X = PCA(n_components=50).fit_transform(X / 255)
embedding = FVHD(device="auto", random_state=0).fit_transform(X)

plt.scatter(*embedding.T, c=y.astype(int), cmap="tab10", s=0.1)
plt.show()
```

Reducing the data to 50 dimensions first makes the neighbour search much cheaper. The options you are most likely to change:

| Option | Default | Effect |
|---|---|---|
| `device` | `"cpu"` | `"cuda"`, `"mps"`, or `"auto"` to pick by the hardware and the size of the data |
| `nn` | 8 | Nearest neighbours per point. Raise it if FVHD warns that the graph is disconnected |
| `epochs` | 2000 | Length of the fit. `epochs=1000, mutual_neighbors_epochs=200` fits faster, at a small cost in class purity; see [Choosing `epochs`](https://github.com/langMonk/FVHD/wiki/Parameters#choosing-epochs) |
| `mutual_neighbors_epochs` | 300 | A late phase that separates the classes; `None` keeps more global structure instead |
| `random_state` | `None` | Seed; the same seed repeats the embedding exactly on the CPU |

All options are described in [Parameters](https://github.com/langMonk/FVHD/wiki/Parameters). A precomputed neighbour graph can replace `X`; see [Neighbour graphs](https://github.com/langMonk/FVHD/wiki/Neighbour-graphs).

## FVHD, UMAP and t-SNE

The figure at the top compares FVHD with [UMAP](https://github.com/lmcinnes/umap) and t-SNE ([openTSNE](https://github.com/pavlin-policar/openTSNE)), each with its default settings. The data is 60,000 images each of MNIST (10 digits) and EMNIST (the balanced split: 47 letters and digits), reduced to 50 dimensions with PCA. Scores are means over 5 seeds, from `python -m benchmarks` on an Apple M4 Max:

| Data | Method | `cf10` | `AUC R_NX` | `triplet` | Time, CPU | Time, MPS |
|---|---|---|---|---|---|---|
| MNIST | FVHD | 0.961 | 0.302 | **0.650** | 1.7 s | **1.1 s** |
| | UMAP | 0.954 | 0.245 | 0.606 | 2.9 s | – |
| | t-SNE | **0.963** | **0.367** | 0.621 | 41.3 s | – |
| EMNIST | FVHD | 0.672 | 0.247 | **0.629** | 1.7 s | **1.1 s** |
| | UMAP | 0.585 | 0.205 | 0.597 | 2.9 s | – |
| | t-SNE | **0.689** | **0.315** | 0.609 | 41.7 s | – |

- `cf10`: share of a point's 10 nearest neighbours in the embedding that have its class; class separation
- `AUC R_NX`: how well neighbourhoods of every size are kept, from 0 (random) to 1
- `triplet`: share of random triplets whose order of distances is kept; global structure, from 0.5 (random) to 1

FVHD separates the classes nearly as well as t-SNE, far better than UMAP on EMNIST, and keeps the most global structure. t-SNE keeps local neighbourhoods best, at 25–40 times the time of FVHD; FVHD keeps them better than UMAP. FVHD's late phase draws each class into a tight cluster, so its clusters look smaller and further apart.

Times include the neighbour search, 0.8 s of FVHD's total. They are medians, so they leave out the first fit of each process, in which FVHD compiles its step (1.8 s for that fit on MPS, 2.5 s on the CPU) and UMAP its Numba code. The full tables, with more metrics, are in [`benchmarks/results/comparison.md`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/comparison.md) and [`comparison-cpu.md`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/comparison-cpu.md).

## Speed

Every epoch costs O(N), so FVHD scales to large data. On all 814,255 images of EMNIST ByClass (62 classes), reduced to 50 dimensions, with one seed:

| Method | Time | `cf10` | `AUC R_NX` | `triplet` |
|---|---|---|---|---|
| FVHD, MPS | **11.3 s** | 0.722 | 0.228 | **0.645** |
| FVHD, CPU | 18.1 s | 0.722 | 0.227 | **0.645** |
| UMAP | 84.2 s | 0.680 | 0.180 | 0.584 |
| t-SNE | 420 s | **0.734** | **0.258** | 0.595 |

At this size FVHD is 7 times faster than UMAP and 37 times faster than t-SNE on MPS, and keeps the most global structure. Its times include 4.7 s of approximate neighbour search and the compilation of its step. An epoch of 1,000,000 points takes 1.7 ms on MPS and 6.5 ms on the CPU, and 10,000,000 points fit on one GPU; see [Performance](https://github.com/langMonk/FVHD/wiki/Performance).

## Documentation

Everything else is in the [wiki](https://github.com/langMonk/FVHD/wiki): every parameter, how the method works and why its defaults were chosen, neighbour graphs, devices and memory, and how to run the benchmarks.

## References

The method is described in:

- B. Minch, M. Nowak, R. Wcisło, W. Dzwinel, *GPU-embedding of kNN-graph representing large and high-dimensional data*, ICCS 2020.
- B. Minch, R. Łazarz, W. Dzwinel, *What will happen when we radically simplify t-SNE and UMAP visualization algorithms? Is it worth doing so?*, ICCS 2023.

## Citation

If you use this software in your research, please cite:

```
@misc{fvhd2025,
  author = {Minch, Bartosz, Ręka, Filip and Dzwinel, Witold},
  title = {FVHD: Fast Visualization of High-Dimensional Data},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/langMonk/fvhd}
}
```

## License

MIT; see [LICENSE.md](https://github.com/langMonk/FVHD/blob/main/LICENSE.md).
