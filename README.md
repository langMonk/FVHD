# FVHD: Fast Visualization of High-Dimensional Data

FVHD is a Python library for efficient visualization of high-dimensional data using force-directed graph layout algorithms. It provides an implementation of high-dimensional data visualization with neighbor-based force calculations.

## Features

- Fast neighbor search using scikit-learn's NearestNeighbors
- Force-directed graph layout optimization
- Support for both optimizer-based and force-directed methods
- Automatic parameter adaptation
- Efficient binary graph storage format

## Installation

FVHD requires Python 3.11+. We recommend using [uv](https://docs.astral.sh/uv/) for dependency management:

1.  **Install uv** (if missing):
    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    ```

2.  **Sync dependencies**:
    ```bash
    uv sync
    ```

3.  **Run scripts**:
    ```bash
    uv run python your_script.py
    ```

## Quick Start

```python
import torch
import pandas as pd
from fvhd import FVHD
from fvhd.knn import Graph, NeighborConfig, NeighborGenerator

X = torch.rand(1000, 784)
df = pd.DataFrame(X.numpy())

config = NeighborConfig(metric="euclidean")
generator = NeighborGenerator(df=df, config=config)
graph_knn, graph_mutual = generator.run(nn=32)

fvhd = FVHD(
    n_components=2,
    nn=8,
    rn=2,
    epochs=2000,
    device="cuda" if torch.cuda.is_available() else "cpu",
    velocity_limit=True,
)

embeddings = fvhd.fit_transform(X, graph=graph_knn)
```

Neighbour graphs never include the point itself. If you pass your own `nn_idx` or `graph`, self entries are removed, and every point needs at least `nn` other neighbours.

The mutual graph has the same shape as the neighbour graph. Where a neighbour is not mutual, the entry is the point's own index, which exerts no force.

In the late phase, kept neighbours attract with a force of constant size, whatever their distance. A neighbour is kept if the point is among its `nn * mutual_helper_factor` nearest neighbours. A graph you pass needs that many columns for the full filter; with fewer, the filter uses the columns it has. With the default `nn=8` that is 32 columns, as in the example above.

The constant-size force is the gradient of the Euclidean distance, not of the L1 norm that ICCS 2023 describes. A true Manhattan force and a Huber-like force both scored lower on MNIST, EMNIST and the torus, and higher on the grid. Many points move at the velocity limit in this phase, so the decaying step size sets how far they move, and a late phase of 600 epochs gave the same scores as 300.

The late phase raises class purity a lot but lowers global structure: triplet accuracy falls from 0.633 to 0.610 on MNIST and from 0.629 to 0.591 on EMNIST. Set `mutual_neighbors_epochs=None` if global structure matters more.

### Shared-neighbour weights

With `shared_neighbors=15`, each neighbour edge is weighted by the Jaccard overlap of its two points' neighbourhoods, each the point itself and its 15 nearest neighbours. The weights are scaled to a mean of 1, so edges between points with many common neighbours pull harder, and edges that bridge two groups pull less. They apply in both phases and with an optimizer. When FVHD searches the neighbours itself, it finds at least 15; a graph you pass with fewer columns gives weights from the columns it has. The weights take about 0.1 s for 60,000 points.

In the benchmark (5 seeds, default mode), the weights kept more of each neighbourhood and some global structure, at a small cost in class purity over large neighbourhoods:

| | `Q_NX(15)` | `AUC R_NX` | `triplet` | `cf100` |
|---|---|---|---|---|
| MNIST | 0.218 → 0.279 | 0.248 → 0.278 | 0.610 → 0.614 | 0.961 → 0.957 |
| EMNIST | 0.240 → 0.291 | 0.210 → 0.234 | 0.590 → 0.604 | 0.619 → 0.592 |
| Grid | 0.687 → 0.704 | 0.694 → 0.713 | 0.939 → 0.946 | – |
| Torus | 0.641 → 0.650 | 0.608 → 0.605 | 0.947 → 0.950 | – |
| Digits | 0.388 → 0.440 | 0.337 → 0.357 | 0.672 → 0.667 | 0.941 → 0.942 |

With 30 neighbours the gains are a little smaller, and so is the loss on EMNIST (`cf100` 0.607). The option is off by default: it was tested on these five datasets only, and it adds weights to the binary graph of the published method.

## Example with MNIST

```python
from fvhd import FVHD

fvhd = FVHD(n_components=2, nn=8, rn=2, epochs=2000, device="cuda")

embeddings = fvhd.fit_transform(X)
```

## Parameters

- `n_components`: Output dimensionality (default: 2)
- `nn`: Number of nearest neighbors (default: 8)
- `rn`: Number of random neighbors (default: 2)
- `rn_resample_every`: Epochs between new random neighbours (default: 1; `0` draws them once, as in the published method). Ignored with an `optimizer`, which always keeps them fixed
- `c`: Weight of the random pairs (default: `None`, which picks 2 for `rn_targets="distance"`, 0.1 for `rn_targets="unit"` or with an `optimizer`, and 30 for `kernel="cauchy"`)
- `rn_targets`: Target distance of each random pair: `"distance"` (default), its distance in `X` scaled to a mean of 1, or `"unit"`, always 1 as in the published method. Ignored with `kernel="cauchy"`. See [Random-pair targets](#random-pair-targets)
- `kernel`: Force along the edges: `"stress"` (default) or the heavy-tailed `"cauchy"`. See [Cauchy kernel](#cauchy-kernel)
- `eta`: Initial learning rate (default: 0.2)
- `schedule`: How the learning rate changes: `"linear"` decay to zero (default), `"cosine"`, `"constant"` or `"autoadapt"`
- `epochs`: Number of optimization epochs (default: 2000)
- `init`: Initial embedding: `"pca"` (default), `"random"` or an array of shape `(N, n_components)`
- `random_state`: Seed for the start and the random neighbours (default: `None`, which follows `torch.manual_seed`)
- `device`: Computation device ("cpu", "cuda", "mps")
- `autoadapt`: Deprecated; `True` selects `schedule="autoadapt"` and `False` selects `schedule="constant"`
- `velocity_limit`: Enable velocity limiting for stability
- `mutual_neighbors_epochs`: Length of the late phase, in epochs (default: 300; `None` turns it off). Ignored with an `optimizer`
- `mutual_helper_factor`: Size of the late-phase helper graph, in multiples of `nn` (default: 4)
- `shared_neighbors`: Weight each neighbour edge by the neighbours its two points share, counting this many per point (default: `None`, which turns it off; at least `nn`). See [Shared-neighbour weights](#shared-neighbour-weights)

`FVHD` follows scikit-learn's estimator conventions: the constructor only stores parameters, and `fit` checks them. It has no `transform`, like scikit-learn's `MDS`, so it can only be the last step of a pipeline.

To keep the settings in one object, pass `FVHD(config=FVHDConfig(...))`. Keyword arguments cannot be combined with `config`.

The same `random_state` gives the same embedding on the CPU. On a GPU the starting point is the same too, but the result can differ slightly between runs.

### Using a PyTorch optimizer

With `optimizer=torch.optim.Adam` (or any other class) the same stress is minimised by autograd:

```
stress = sum over neighbour pairs of d² + c * sum over random pairs of (1 - d)²
```

The optimizer gets `stress / (2 * nn)`, so a plain SGD step moves each point by `lr * force / nn`, whatever the number of points. Start with `lr=0.1` for SGD and Adam. SGD at `lr=1` diverged on every benchmark dataset, and `fit` raises an error when that happens.

The late phase, `schedule` and `rn_resample_every` apply only without an optimizer, and that is the mode to prefer. It gave clearly better class purity than Adam or SGD on MNIST and EMNIST, and higher `AUC R_NX` on every benchmark dataset except the small digits set.

### Initialisation

The first principal components are scaled to a standard deviation of 1 and get a tiny random jitter, so that duplicate points do not start at the same position. If PCA is impossible, because the data is constant or has fewer columns than `n_components`, the start is random.

Every fit starts afresh. To continue from an earlier embedding, pass it as `init`:

```python
longer = FVHD(init=embeddings, epochs=500).fit_transform(X)
```

### Choosing `nn` and `c`

The defaults were picked on MNIST, EMNIST, a 2D grid and a torus. `nn=5, c=0.2` still does slightly better on EMNIST, and it keeps more of the original neighbours on the 1,797 scikit-learn digits.

Fitting warns if the largest connected part of the neighbour graph holds less than 90% of the points. Parts that are not connected are placed arbitrarily relative to each other, so a larger `nn` usually helps. The smallest `nn` that connects the graph is a lower limit, not a good default: on the same data it gave lower class purity for the images and lower `AUC R_NX` for the grid and torus than `nn=8`.

## Saving a Neighbour Graph

The neighbour search can be done once and its graph reused:

```python
generator.save_binary("graph.bin")

graph = Graph()
graph.load_binary("graph.bin", nn_count=32)
embeddings = fvhd.fit_transform(X, graph=graph)
```

`nn_count` can be smaller than the number of stored neighbours; the nearest ones are loaded. Files that are truncated or have rows of different lengths are rejected.

The layout is the one [viskit](https://github.com/langMonk/viskit) loads, with little-endian values and no padding:

| Part | Content |
|---|---|
| Header | ASCII text `<points>;<neighbours per point>;8`, then a newline |
| Magic number | `0x01020304` as a 64-bit integer |
| Edges | For each point in order, for each neighbour from nearest to farthest: its index (int64) and distance (float32) |

## Benchmarks

Quality and speed benchmarks, with committed baseline results, are described in [benchmarks/README.md](benchmarks/README.md).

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

This project is licensed under the MIT License - see the LICENSE.md file for details.
