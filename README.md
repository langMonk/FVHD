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

The filter keeps the edges whose two points list each other. viskit's `Reverse` generator does the opposite: it removes those edges and keeps the one-sided ones, unless all of a point's edges are mutual. In the benchmark (3 seeds), that direction lowered `cf10` from 0.964 to 0.935 on MNIST, from 0.674 to 0.604 on EMNIST and from 0.985 to 0.969 on the digits. That is below the 0.959, 0.643 and 0.982 of a late phase on the unfiltered graph. It raised triplet accuracy by at most 0.007. On the grid and the torus every edge is mutual, so the direction makes no difference there.

The constant-size force is the gradient of the Euclidean distance, not of the L1 norm that ICCS 2023 describes. A true Manhattan force and a Huber-like force both scored lower on MNIST, EMNIST and the torus, and higher on the grid. Many points move at the velocity limit in this phase, so the decaying step size sets how far they move, and a late phase of 600 epochs gave the same scores as 300.

The late phase raises class purity a lot but lowers global structure. With the default targets, `cf10` rises from 0.669 to 0.964 on MNIST and from 0.171 to 0.674 on EMNIST, while triplet accuracy falls from 0.691 to 0.632 and from 0.667 to 0.617. Without the late phase FVHD keeps about as much global structure as PCA (0.690 on MNIST, 0.674 on EMNIST), so set `mutual_neighbors_epochs=None` if that matters more than the classes.

### Random-pair targets

FVHD pulls each random pair toward a target distance. In the published method every target is 1, so the layout of the clusters does not depend on how far apart they are in `X`, and much of the global structure is lost. With `rn_targets="distance"`, the default, the target is the pair's distance in `X` divided by the mean distance of random pairs, so the targets still average 1. The neighbour graph stays binary.

Each point gets a pool of 32 random partners when the fit starts, and their distances are computed once. Every epoch draws `rn` columns of the pool, so the pairs still change each epoch at the cost of selecting two columns. The pool takes 256 bytes per point. Partners passed as `rn_idx`, or drawn once with `rn_resample_every=0`, get their distances directly.

The default `c` rises from 0.1 to 2 with these targets, as the sweep below favours. In the benchmark (5 seeds), from `rn_targets="unit"` with `c=0.1` to the defaults:

| | `cf10` | `cf100` | `Q_NX(15)` | `AUC R_NX` | `triplet` | `spearman` |
|---|---|---|---|---|---|---|
| MNIST | 0.966 → 0.964 | 0.962 → 0.959 | 0.218 → 0.229 | 0.247 → 0.261 | 0.610 → 0.632 | 0.302 → 0.400 |
| EMNIST | 0.672 → 0.674 | 0.617 → 0.621 | 0.239 → 0.247 | 0.210 → 0.225 | 0.590 → 0.617 | 0.213 → 0.340 |
| Digits | 0.986 → 0.986 | 0.941 → 0.934 | 0.390 → 0.446 | 0.339 → 0.375 | 0.672 → 0.696 | 0.486 → 0.556 |
| Grid | – | – | 0.687 → 0.790 | 0.694 → 0.786 | 0.939 → 0.976 | 0.973 → 0.995 |
| Torus | – | – | 0.643 → 0.640 | 0.607 → 0.619 | 0.947 → 0.961 | 0.984 → 0.991 |

Triplet accuracy and `spearman`, the measures of global structure, rise on every dataset, triplet accuracy by at least 0.02 on four of them. `AUC R_NX` rises on all five. `cf10` changes by at most 0.002; `cf100` falls by 0.003 on MNIST and by 0.007 on the digits, where its spread over seeds is 0.010. Seed standard deviations of `cf10`, `AUC R_NX` and triplet accuracy are at most 0.006. The embedding takes about 8% longer than with unit targets.

Variants compared first (3 seeds):
- **`c`:** 1 keeps the most class purity on EMNIST (`cf10` 0.681) but gains less triplet accuracy (+0.015 on MNIST). 3 gains more (+0.029) but lowers EMNIST `cf10` to 0.663.
- **Two or three target levels** from quantiles of the distances, closer to FVHD's binary distances, kept slightly more class purity on EMNIST but less global structure on four datasets, most on the grid (`AUC R_NX` 0.745 and 0.764 against 0.787).
- **Pool size:** 16 and 64 partners scored alike, and 8 lowered MNIST `cf10` by 0.003. New partners every epoch scored like a pool (one seed) but were slower: their distances cost 0.3–0.6 ms per epoch on MPS.
- **Mid-near pairs**, PaCMAP's third edge type (the second nearest of six random points, pulled to a target and faded out over the first 30–50% of epochs), left triplet accuracy unchanged with unit targets: 0.610–0.611 on MNIST and 0.590–0.591 on EMNIST (one seed).
- With these targets `nn=8`, `rn=2` and 300 late epochs stay best: `nn=5`, `rn=3` or 150 late epochs raise triplet accuracy further but lower `cf10` on MNIST and EMNIST by 0.004–0.013.

The targets support the metrics `euclidean`, `l2`, `minkowski` (with p = 2), `sqeuclidean`, `manhattan`, `l1`, `cityblock`, `chebyshev`, `cosine` and `precomputed`; with another `metric`, set `rn_targets="unit"`. `schedule="autoadapt"` was tuned for unit targets: with distance targets its step size stays at the maximum, so it no longer settles.

### Cauchy kernel

`kernel="cauchy"` replaces the stress along every edge with heavy-tailed terms in the style of Neg-t-SNE, against the crowding that both ICCS papers describe:

```
loss = 2 * sum over neighbour pairs of log(1 + d²/2) + c * 2 * sum over random pairs of log(1 + 1/(1 + d²))
```

Near 0 the neighbour pull equals that of the stress, but it peaks at 0.71 at distance √2 and then fades as 1/d. The push between random pairs stays finite at distance 0 and fades as 1/d³. There are no target distances, so `rn_targets` does not apply, and the default `c` is 30. The late phase keeps its constant-size pull on the filtered neighbours. The cost is the same O(M), and the embedding takes about 12% longer than with the default stress.

In the benchmark (5 seeds), from the default stress to the Cauchy kernel:

| | `cf10` | `cf100` | `Q_NX(15)` | `AUC R_NX` | `triplet` | `spearman` |
|---|---|---|---|---|---|---|
| MNIST | 0.964 → 0.966 | 0.959 → 0.964 | 0.229 → 0.250 | 0.261 → 0.271 | 0.632 → 0.619 | 0.400 → 0.323 |
| EMNIST | 0.674 → 0.679 | 0.621 → 0.621 | 0.247 → 0.249 | 0.225 → 0.226 | 0.617 → 0.592 | 0.340 → 0.251 |
| Digits | 0.986 → 0.984 | 0.934 → 0.941 | 0.446 → 0.438 | 0.375 → 0.369 | 0.696 → 0.685 | 0.556 → 0.509 |
| Grid | – | – | 0.790 → 0.751 | 0.786 → 0.769 | 0.976 → 0.971 | 0.995 → 0.993 |
| Torus | – | – | 0.640 → 0.644 | 0.619 → 0.620 | 0.961 → 0.939 | 0.991 → 0.976 |

The kernel keeps a little more class purity, and on MNIST more of each neighbourhood. The stress with distance targets keeps much more global structure and scores higher on the grid and the digits. Against unit targets, the kernel raises `AUC R_NX` on all five datasets as well, from 0.247 to 0.271 on MNIST and from 0.694 to 0.769 on the grid. Other ways to use the kernel scored lower (1–3 seeds):
- **Without the late phase**, MNIST `cf10` reached 0.955 and EMNIST 0.565, against 0.966 and 0.679 with it.
- **Late phase on the filtered neighbours with the kernel's own pull** instead of the constant one: MNIST `cf10` 0.961, EMNIST 0.595.
- **Stress first, kernel for the last 800 epochs:** the grid fell to `AUC R_NX` 0.599 and the torus to triplet accuracy 0.818.
- **Smaller `c`:** 10 keeps more of the torus (triplet 0.952 against 0.938) but less of the grid (`AUC R_NX` 0.746 against 0.769); 2 is too weak (digits triplet 0.650).
- **Distance-weighted push**, each random pair pushed in proportion to its target, lowered the grid's `AUC R_NX` to 0.729. Adding the stress of the random pairs, with targets scaled to the embedding, raised MNIST triplet accuracy to 0.637 but EMNIST only to 0.608, needs a weight of its own and was 20% slower.

The kernel is an option of FVHD rather than a separate method: it keeps the binary neighbour graph, the random pairs, the late phase and the cost, and changes only the force along each edge. It is not the default, because the stress with distance targets scores as well or better on most measures and is faster.

### Shared-neighbour weights

With `shared_neighbors=15`, each neighbour edge is weighted by the Jaccard overlap of its two points' neighbourhoods, each the point itself and its 15 nearest neighbours. The weights are scaled to a mean of 1, so edges between points with many common neighbours pull harder, and edges that bridge two groups pull less. They apply in both phases and with an optimizer. When FVHD searches the neighbours itself, it finds at least 15; a graph you pass with fewer columns gives weights from the columns it has. The weights take about 0.1 s for 60,000 points.

In the benchmark (5 seeds, default mode), the weights keep more of each neighbourhood and some global structure on the images, at a cost in class purity over large neighbourhoods:

| | `Q_NX(15)` | `AUC R_NX` | `triplet` | `cf100` |
|---|---|---|---|---|
| MNIST | 0.231 → 0.284 | 0.262 → 0.295 | 0.632 → 0.647 | 0.959 → 0.943 |
| EMNIST | 0.246 → 0.285 | 0.225 → 0.243 | 0.617 → 0.631 | 0.621 → 0.584 |
| Grid | 0.789 → 0.747 | 0.786 → 0.771 | 0.976 → 0.978 | – |
| Torus | 0.638 → 0.645 | 0.619 → 0.618 | 0.961 → 0.963 | – |
| Digits | 0.447 → 0.478 | 0.374 → 0.392 | 0.695 → 0.703 | 0.934 → 0.912 |

With `rn_targets="unit"`, the earlier default, they cost less class purity (`cf100` 0.961 → 0.957 on MNIST and 0.619 → 0.592 on EMNIST) and raised the grid's `AUC R_NX` (0.694 → 0.713); 30 neighbours then gave a little less of both. The option is off by default: it was tested on these five datasets only, and it adds weights to the binary graph of the published method.

With Adam (`lr=0.1`, 3 seeds) the weights help more. `cf10` rises from 0.864 to 0.903 on MNIST, from 0.246 to 0.314 on EMNIST and from 0.964 to 0.976 on the digits. `Q_NX(15)` and `AUC R_NX` rise on every dataset except the grid, where they fall from 0.831 to 0.818 and from 0.819 to 0.816.

UMAP-style weights were compared too (3 seeds): the fuzzy union of the membership strengths from 15-neighbour distances, scaled to a mean of 1. They lost less class purity than the Jaccard weights (EMNIST `cf100` 0.612 against 0.584) but gained less (MNIST `Q_NX(15)` 0.255 against 0.282). Jaccard weights raised to the power 0.5 land at almost the same point. Against them, the UMAP-style weights scored 0.008–0.019 higher in `AUC R_NX` on the images and the torus, but lower in `Q_NX(15)` on the grid (0.737 against 0.763) and the torus (0.619 against 0.644). They also need the neighbour distances and a search per point, so FVHD offers only the Jaccard weights.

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
- `compile`: Compile the force step with `torch.compile` (default: `None`, which compiles on `"mps"` when the fit is long enough to repay it). Ignored with an `optimizer`. See [Devices and speed](#devices-and-speed)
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
stress = sum over neighbour pairs of d² + c * sum over random pairs of (t - d)²
```

where `t` is the pair's target, or the Cauchy loss above with `kernel="cauchy"`. With an optimizer the random pairs stay fixed, and there is no late phase to sharpen the classes again, so `c` defaults to 0.1 with distance targets too: with `c=2`, Adam lowered MNIST `cf10` to 0.629.

The optimizer gets `stress / (2 * nn)`, so a plain SGD step moves each point by `lr * force / nn`, whatever the number of points. Start with `lr=0.1` for SGD and Adam. SGD at `lr=1` diverged on every benchmark dataset, and `fit` raises an error when that happens.

The late phase, `schedule` and `rn_resample_every` apply only without an optimizer, and that is the mode to prefer. It gave clearly better class purity than Adam or SGD on MNIST and EMNIST, and higher `AUC R_NX` on every benchmark dataset except the small digits set. The Cauchy kernel suits Adam better than the stress does: MNIST `cf10` 0.950 against 0.865 (one seed, `lr=0.1`), still below the 0.964 of the default mode.

### Initialisation

The first principal components are scaled to a standard deviation of 1 and get a tiny random jitter, so that duplicate points do not start at the same position. If PCA is impossible, because the data is constant or has fewer columns than `n_components`, the start is random.

Every fit starts afresh. To continue from an earlier embedding, pass it as `init`:

```python
longer = FVHD(init=embeddings, epochs=500).fit_transform(X)
```

### Choosing `nn` and `c`

The defaults were picked on MNIST, EMNIST, a 2D grid and a torus. With distance targets, `nn=5` keeps more global structure and raises `AUC R_NX`, but lowers class purity on MNIST (`cf10` 0.952) and EMNIST (0.664). With `rn_targets="unit"`, `c=0.1` suits the grid and torus best; `c` of 1–2 does better on EMNIST and the digits.

Fitting warns if the largest connected part of the neighbour graph holds less than 90% of the points. Parts that are not connected are placed arbitrarily relative to each other, so a larger `nn` usually helps. The smallest `nn` that connects the graph is a lower limit, not a good default: on the same data it gave lower class purity for the images and lower `AUC R_NX` for the grid and torus than `nn=8`.

## Devices and speed

After the neighbour search the fit runs on `device`. Only the graph, the start and the random pairs are copied there, and nothing is read back until the end, except the stress that `verbose` prints every 100 epochs.

`compile` fuses each epoch into a few GPU kernels with `torch.compile`. The first fit in a process spends about 1.7 s on it, mostly importing the compiler, and each new data size or setting about 0.6 s more. So `compile=None` turns it on for `"mps"` only when points × epochs is at least 3 × 10⁸, for example 150,000 points over 2,000 epochs, or 10⁸ once the compiler is loaded (`torchvision` loads it, for example). Pass `compile=True` when fitting many times in one process. If compiling fails, the fit warns and runs without it. It is off by default on `"cuda"`, where it is untested, and on the CPU, where it failed to build on macOS.

Milliseconds per epoch on an Apple M4 Max with the defaults (`nn=8`, `rn=2`, distance targets), from the difference between fits of 100 and 600 epochs:

| Device | Points | `compile=False` | `compile=True` |
|---|---|---|---|
| `mps` | 60,000 | 0.67 | 0.094 |
| `mps` | 1,000,000 | 5.7 | 1.8 |
| `cpu` | 60,000 | 2.3 | – |
| `cpu` | 1,000,000 | 18 | – |

Compiled epochs of the late phase take up to a third longer. A fit of MNIST takes 0.24 s compiled, 1.45 s on `"mps"` without compiling and 4.8 s on the CPU. Fresh random pairs, with `rn_targets="unit"` or `kernel="cauchy"`, are drawn outside the compiled step and add about 0.1 ms per epoch.

At its peak the device holds about 500 MiB per million points, measured without compiling, which keeps more temporary tensors. Half of it is the 32 candidate random partners of each point and their target distances; with `rn_targets="unit"` it is about 250 MiB.

On a GPU the forces on a point are added in a varying order, so a test compares devices by quality rather than by coordinates: on the digits, every device must reach the class purity and trustworthiness of the CPU within 0.01.

## Saving a Neighbour Graph

The neighbour search can be done once and its graph reused:

```python
generator.save_binary("graph.bin")

graph = Graph()
graph.load_binary("graph.bin", nn_count=32)
embeddings = fvhd.fit_transform(X, graph=graph)
```

`nn_count` can be smaller than the number of stored neighbours; the nearest ones are loaded. Files that are truncated or have rows of different lengths are rejected.

The graph is enough to fit without the data, which then never has to fit in memory. The start and the random pairs must not need `X`:

```python
fvhd = FVHD(init="random", rn_targets="unit")
embeddings = fvhd.fit_transform(None, graph=graph)
```

`kernel="cauchy"` works without `X` too. Even with `X`, only the graph, the start and the random pairs are copied to the device, not `X` itself.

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
