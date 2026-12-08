# FVHD: Fast Visualization of High-Dimensional Data

FVHD embeds high-dimensional data in 2 or 3 dimensions for visualisation. It keeps only a binary nearest-neighbour graph and a few random pairs per point, and lays them out with a force-directed method in which every epoch costs O(N). It runs on the CPU, on CUDA and on Apple silicon GPUs (MPS). The method comes from the [ICCS 2020 and ICCS 2023 papers](https://github.com/langMonk/FVHD#references); the [wiki](https://github.com/langMonk/FVHD/wiki) describes how this implementation extends it.

![FVHD, UMAP and t-SNE embeddings of MNIST, all of EMNIST ByClass and the 11 million events of HIGGS; image classes by colour and label, HIGGS by the share of signal events in each pixel](https://raw.githubusercontent.com/langMonk/FVHD/main/benchmarks/results/fvhd-umap-tsne.png)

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
| `random_state` | `None` | Seed; the same seed repeats the embedding exactly on the CPU, and on MPS and CUDA in 2 or 3 dimensions |

All options are described in [Parameters](https://github.com/langMonk/FVHD/wiki/Parameters). A precomputed neighbour graph can replace `X`; see [Neighbour graphs](https://github.com/langMonk/FVHD/wiki/Neighbour-graphs). `X` can also be a SciPy sparse matrix; see [Sparse data](#sparse-data).

## FVHD, UMAP and t-SNE

The figure at the top compares FVHD with [UMAP](https://github.com/lmcinnes/umap) and t-SNE ([openTSNE](https://github.com/pavlin-policar/openTSNE)), each with its default settings, on data of growing size:

- **MNIST:** 60,000 images of 10 digits.
- **EMNIST ByClass:** all 814,255 images of 62 letters and digits.
- **[HIGGS](https://archive.ics.uci.edu/dataset/280/higgs):** 11,000,000 simulated collision events with 28 features, each either signal or background.

The images are reduced to 50 dimensions with PCA. Millions of dots hide one another, so the HIGGS panels show the share of signal events in each pixel instead, faded where few events fall. Each caption gives the time on the CPU and the `cf10` of the panel, over 5 seeds on MNIST and from one run elsewhere (see [Speed](#speed)).

All three methods run on the CPU of the same Apple M4 Max, so their times compare like with like. FVHD can also run on the GPU (MPS), which UMAP and openTSNE cannot; the tables give that time separately.

On 60,000 images each of MNIST and EMNIST (the balanced split: 47 letters and digits), reduced to 50 dimensions with PCA, the scores are means over 5 seeds, from `python -m benchmarks`:

| Data | Method | `cf10` | `AUC R_NX` | `triplet` | Time, CPU | FVHD on MPS |
|---|---|---|---|---|---|---|
| MNIST | FVHD | 0.962 | 0.306 | **0.649** | **1.8 s** | 1.0 s |
| | UMAP | 0.954 | 0.245 | 0.606 | 2.9 s | – |
| | t-SNE | **0.963** | **0.367** | 0.621 | 41.3 s | – |
| EMNIST | FVHD | 0.685 | 0.264 | **0.634** | **1.8 s** | 1.0 s |
| | UMAP | 0.585 | 0.205 | 0.597 | 2.9 s | – |
| | t-SNE | **0.689** | **0.315** | 0.609 | 41.7 s | – |

- `cf10`: share of a point's 10 nearest neighbours in the embedding that have its class; class separation
- `AUC R_NX`: how well neighbourhoods of every size are kept, from 0 (random) to 1
- `triplet`: share of random triplets whose order of distances is kept; global structure, from 0.5 (random) to 1

FVHD separates the classes nearly as well as t-SNE, far better than UMAP on EMNIST, and keeps the most global structure. t-SNE keeps local neighbourhoods best, at 23 times the time of FVHD; FVHD keeps them better than UMAP. FVHD's late phase draws each class into a tight cluster, so its clusters look smaller and further apart. On MPS, FVHD scores within 0.001 of the CPU.

Times include the neighbour search, 0.8 s of FVHD's total. They are medians, so they leave out the first fit of each process, in which FVHD loads its compiled CPU step (2.0 s for that fit) and UMAP compiles its Numba code. On MPS, FVHD's first fit takes only 0.1 s longer. The full tables, with more metrics, are in [`benchmarks/results/comparison.md`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/comparison.md), with FVHD on the CPU in [`comparison-cpu.md`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/comparison-cpu.md).

## Speed

Every epoch costs O(N), so FVHD scales to large data. One seed each, all three methods on the CPU of an Apple M4 Max:

| Data | Method | `cf10` | `AUC R_NX` | `triplet` | `spearman` | Time, CPU | FVHD on MPS |
|---|---|---|---|---|---|---|---|
| EMNIST ByClass, 814,255 × 50 | FVHD | 0.731 | 0.236 | **0.647** | **0.432** | **18.1 s** | 7.4 s |
| | UMAP | 0.680 | 0.180 | 0.584 | 0.224 | 84.8 s | – |
| | t-SNE | **0.734** | **0.257** | 0.595 | 0.260 | 436 s | – |
| HIGGS, 11,000,000 × 28 | FVHD | 0.544 | 0.107 | **0.666** | **0.566** | **374 s** | 165 s |
| | UMAP | 0.532 | 0.073 | 0.552 | 0.106 | 814 s | – |
| | t-SNE | **0.562** | **0.112** | 0.562 | 0.113 | 5.1 h | – |

- `spearman`: rank correlation between the distances of random pairs before and after; global structure

On the CPU, FVHD is 4.7 times faster than UMAP and 24 times faster than t-SNE on EMNIST ByClass. On HIGGS it is 2.2 times faster than UMAP and 49 times faster than t-SNE, and keeps far more of the global structure. On MPS it runs 2.3–2.5 times faster still, with scores within 0.002 of the CPU. No method separates the HIGGS classes: `cf10` stays near 0.53, the share of signal events.

FVHD's times include the neighbour search (4.8 s on EMNIST ByClass, 76 s on HIGGS). An epoch of 1,000,000 points takes 6.5 ms on the CPU and 0.9 ms on MPS; see [Performance](https://github.com/langMonk/FVHD/wiki/Performance). On HIGGS, the FVHD run peaked at about 28 GB of memory on the CPU and on MPS, scoring included. The full tables are in [`benchmarks/results`](https://github.com/langMonk/FVHD/tree/main/benchmarks/results): `emnist-byclass.md` and `higgs.md`, with FVHD on the CPU in `emnist-byclass-cpu.md` and `higgs-cpu.md`.

## Sparse data

`X` can be a SciPy sparse matrix, such as TF-IDF vectors of documents or binary fingerprints of molecules:

```python
embedding = FVHD(metric="cosine").fit_transform(X)  # X: scipy.sparse matrix
```

FVHD searches the neighbours on the sparse rows themselves. The exact search handles `euclidean`, `cosine` and `manhattan`; above 30,000 points, or for other metrics such as `jaccard`, FVHD uses PyNNDescent. Don't reduce sparse data with a truncated SVD first, as you would images with PCA: on 20 Newsgroups, reducing to 50 dimensions lowered FVHD's `cf10` from 0.41 to 0.32, because the neighbours found in the reduced data are less often from the same newsgroup.

![FVHD, UMAP and t-SNE embeddings of 20 Newsgroups, coloured and labelled by newsgroup](https://raw.githubusercontent.com/langMonk/FVHD/main/benchmarks/results/newsgroups.png)

[20 Newsgroups](https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset) holds 18,182 posts with at least one of the 1,500 most frequent words, as TF-IDF vectors with 2% non-zeros. Every method uses the cosine distance; the scores are means over 5 seeds:

| Method | `cf10` | `cf100` | `AUC R_NX` | Time, CPU | FVHD on MPS |
|---|---|---|---|---|---|
| FVHD | 0.416 | **0.352** | 0.167 | 2.8 s | 2.6 s |
| UMAP | 0.376 | 0.347 | 0.115 | **1.4 s** | – |
| t-SNE | **0.430** | 0.343 | **0.221** | 22.5 s | – |

FVHD separates the newsgroups nearly as well as t-SNE in an eighth of the time, and better than UMAP. t-SNE keeps local neighbourhoods best; UMAP is the fastest, because the exact neighbour search takes 2.2 s of FVHD's time. No method keeps global structure here (`triplet` 0.52 for all three), because 96% of random pairs of posts lie at a cosine distance above 0.9: half of them share no word. The full tables are in [`newsgroups.md`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/newsgroups.md) and [`newsgroups-cpu.md`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/newsgroups-cpu.md).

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
