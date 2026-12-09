# FVHD: Fast Visualization of High-Dimensional Data

FVHD embeds high-dimensional data in 2 or 3 dimensions for visualisation. It keeps only a binary nearest-neighbour graph and a few random pairs per point, and lays them out with a force-directed method in which every epoch costs O(N). It runs on the CPU, on CUDA and on Apple silicon GPUs (MPS). The method comes from the [ICCS 2020 and ICCS 2023 papers](https://github.com/langMonk/FVHD#references); the [wiki](https://github.com/langMonk/FVHD/wiki) describes how this implementation extends it.

![FVHD, UMAP and t-SNE embeddings of MNIST, all of EMNIST ByClass, 20 Newsgroups and the 11 million events of HIGGS; classes by colour and label, HIGGS by the share of signal events in each pixel](https://raw.githubusercontent.com/langMonk/FVHD/main/benchmarks/results/fvhd-umap-tsne.png)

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

The figure at the top compares FVHD with [UMAP](https://github.com/lmcinnes/umap) and t-SNE ([openTSNE](https://github.com/pavlin-policar/openTSNE)), each with its default settings, on four datasets:

- **MNIST:** 60,000 images of 10 digits.
- **EMNIST ByClass:** all 814,255 images of 62 letters and digits.
- **[20 Newsgroups](https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset):** 18,182 posts to 20 newsgroups, as sparse TF-IDF vectors of the 1,500 most frequent words; see [Sparse data](#sparse-data).
- **[HIGGS](https://archive.ics.uci.edu/dataset/280/higgs):** 11,000,000 simulated collision events with 28 features, each either signal or background.

The images are reduced to 50 dimensions with PCA; the posts stay sparse. Millions of dots hide one another, so the HIGGS panels show the share of signal events in each pixel instead, faded where few events fall. Each caption gives the time on the CPU and the `cf10` of the panel, over 5 seeds on MNIST and 20 Newsgroups and from one run elsewhere (see [Speed](#speed)).

All three methods run on the CPU of the same Apple M4 Max, so their times compare like with like. FVHD can also run on the GPU (MPS), which UMAP and openTSNE cannot; the tables give that time separately.

The tables also give [PaCMAP](https://github.com/YingfanWang/PaCMAP) and [TriMap](https://github.com/eamid/trimap), with their default settings. TriMap's own neighbour search returned a single neighbour per point when built on Apple silicon, so it gets the graph FVHD would search: exact up to 100,000 points, approximate with PyNNDescent above.

On 60,000 images each of MNIST and EMNIST (the balanced split: 47 letters and digits), reduced to 50 dimensions with PCA, the scores are means over 5 seeds, from `python -m benchmarks`:

| Data | Method | `cf10` | `AUC R_NX` | `triplet` | Time, CPU | FVHD on MPS |
|---|---|---|---|---|---|---|
| MNIST | FVHD | 0.962 | 0.306 | **0.649** | **1.8 s** | 1.0 s |
| | UMAP | 0.954 | 0.245 | 0.606 | 2.9 s | – |
| | t-SNE | **0.963** | **0.367** | 0.621 | 41.3 s | – |
| | PaCMAP | 0.957 | 0.231 | 0.611 | 6.4 s | – |
| | TriMap | 0.947 | 0.224 | 0.608 | 8.3 s | – |
| EMNIST | FVHD | 0.685 | 0.264 | **0.634** | **1.8 s** | 1.0 s |
| | UMAP | 0.585 | 0.205 | 0.597 | 2.9 s | – |
| | t-SNE | **0.689** | **0.315** | 0.609 | 41.7 s | – |
| | PaCMAP | 0.579 | 0.182 | 0.583 | 6.6 s | – |
| | TriMap | 0.446 | 0.156 | 0.597 | 8.3 s | – |

- `cf10`: share of a point's 10 nearest neighbours in the embedding that have its class; class separation
- `AUC R_NX`: how well neighbourhoods of every size are kept, from 0 (random) to 1
- `triplet`: share of random triplets whose order of distances is kept; global structure, from 0.5 (random) to 1

FVHD separates the classes nearly as well as t-SNE, far better than UMAP on EMNIST, and keeps the most global structure. t-SNE keeps local neighbourhoods best, at 23 times the time of FVHD; FVHD keeps them better than UMAP. PaCMAP and TriMap score below FVHD on every measure here, and take 3.6–4.6 times as long. FVHD's late phase draws each class into a tight cluster, so its clusters look smaller and further apart. On MPS, FVHD scores within 0.001 of the CPU.

Times include the neighbour search, 0.8 s of FVHD's total. They are medians, so they leave out the first fit of each process, in which FVHD loads its compiled CPU step (2.0 s for that fit) and UMAP compiles its Numba code. On MPS, FVHD's first fit takes only 0.1 s longer. The full tables, with more metrics, are in [`benchmarks/results/comparison.md`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/comparison.md), with FVHD on the CPU in [`comparison-cpu.md`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/comparison-cpu.md) and PaCMAP and TriMap in [`references.md`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/references.md).

## Speed

Every epoch costs O(N), so FVHD scales to large data. One seed each, every method on the CPU of an Apple M4 Max:

| Data | Method | `cf10` | `AUC R_NX` | `triplet` | `spearman` | Time, CPU | FVHD on MPS |
|---|---|---|---|---|---|---|---|
| EMNIST ByClass, 814,255 × 50 | FVHD | 0.731 | 0.236 | **0.647** | **0.432** | **18.1 s** | 7.4 s |
| | UMAP | 0.680 | 0.180 | 0.584 | 0.224 | 84.8 s | – |
| | t-SNE | **0.734** | **0.257** | 0.595 | 0.260 | 436 s | – |
| | PaCMAP | 0.670 | 0.174 | 0.598 | 0.266 | 122 s | – |
| | TriMap | 0.588 | 0.155 | 0.593 | 0.154 | 127 s | – |
| HIGGS, 11,000,000 × 28 | FVHD | 0.544 | 0.107 | **0.666** | **0.566** | **374 s** | 165 s |
| | UMAP | 0.532 | 0.073 | 0.552 | 0.106 | 814 s | – |
| | t-SNE | **0.562** | **0.112** | 0.562 | 0.113 | 5.1 h | – |
| | PaCMAP | 0.528 | 0.073 | 0.581 | 0.187 | 1.5 h | – |
| | TriMap | 0.524 | 0.076 | 0.602 | 0.272 | 1.7 h | – |

- `spearman`: rank correlation between the distances of random pairs before and after; global structure

On the CPU, FVHD is 4.7 times faster than UMAP and 24 times faster than t-SNE on EMNIST ByClass. On HIGGS it is 2.2 times faster than UMAP and 49 times faster than t-SNE, and keeps far more of the global structure. PaCMAP and TriMap take about 7 times as long as FVHD on EMNIST ByClass and 14–17 times as long on HIGGS, and score below it on every measure on both. On MPS FVHD runs 2.3–2.5 times faster still, with scores within 0.002 of the CPU. No method separates the HIGGS classes: `cf10` stays near 0.53, the share of signal events.

FVHD's times include the neighbour search (4.8 s on EMNIST ByClass, 76 s on HIGGS). An epoch of 1,000,000 points takes 6.5 ms on the CPU and 0.9 ms on MPS; see [Performance](https://github.com/langMonk/FVHD/wiki/Performance). On HIGGS, the FVHD run peaked at about 28 GB of memory on the CPU and on MPS, scoring included. PaCMAP and TriMap each peaked at about 49 GB, more than the laptop's 36 GB, so part of their runs went to swap. The full tables are in [`benchmarks/results`](https://github.com/langMonk/FVHD/tree/main/benchmarks/results): `emnist-byclass.md` and `higgs.md`, with FVHD on the CPU in `emnist-byclass-cpu.md` and `higgs-cpu.md`, and PaCMAP and TriMap in `references-large.md`.

## Sparse data

`X` can be a SciPy sparse matrix, such as TF-IDF vectors of documents or binary fingerprints of molecules. FVHD recognises it and needs no other setting:

```python
embedding = FVHD().fit_transform(X)  # X: scipy.sparse matrix
```

FVHD searches the neighbours on the sparse rows themselves. TF-IDF rows have unit length, so the default `euclidean` metric finds the same neighbours as `cosine`; for raw counts pass `metric="cosine"`, and for binary fingerprints `metric="jaccard"`. The exact search handles `euclidean`, `cosine` and `manhattan`; above 30,000 points, or for other metrics, FVHD uses PyNNDescent. Don't reduce sparse data with a truncated SVD first, as you would images with PCA: on 20 Newsgroups, reducing to 50 dimensions lowered FVHD's `cf10` from 0.41 to 0.32, because the neighbours found in the reduced data are less often from the same newsgroup.

20 Newsgroups holds 18,846 posts. Their headers name the newsgroup, so they are removed, with footers and quotes; that leaves 515 posts empty and 149 with none of the 1,500 most frequent words. The other 18,182 posts, in the figure at the top, are TF-IDF vectors of those words with 2% non-zeros. With default settings, over 5 seeds:

| Method | `cf10` | `cf100` | `AUC R_NX` | Time, CPU | FVHD on MPS |
|---|---|---|---|---|---|
| FVHD | 0.416 | **0.352** | 0.167 | 3.1 s | 2.7 s |
| UMAP | 0.375 | 0.346 | 0.115 | **1.4 s** | – |
| t-SNE | **0.426** | 0.340 | **0.221** | 32.5 s | – |
| PaCMAP | 0.298 | 0.285 | 0.079 | 2.4 s | – |
| TriMap | 0.353 | 0.328 | 0.101 | 5.4 s | – |

FVHD separates the newsgroups nearly as well as t-SNE in a tenth of the time, and better than UMAP. t-SNE keeps local neighbourhoods best. UMAP is the fastest, because the exact neighbour search takes 2.4 s of FVHD's 3.1 s. PaCMAP and TriMap separate the newsgroups less well than UMAP. PaCMAP first reduces the posts to 100 dimensions with its own truncated SVD; with `apply_pca=False` its `cf10` rises to 0.356, in 7.4 s. With `metric="cosine"`, `cf10` changes by at most 0.004 and t-SNE takes 22.5 s. No method keeps global structure here (`triplet` 0.52–0.53 for all five), because 96% of random pairs of posts lie at a cosine distance above 0.9: half of them share no word. The full tables are in [`newsgroups-cpu.md`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/newsgroups-cpu.md), with FVHD on MPS in [`newsgroups.md`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/newsgroups.md) and PaCMAP and TriMap in [`references-newsgroups.md`](https://github.com/langMonk/FVHD/blob/main/benchmarks/results/references-newsgroups.md).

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
