# FVHD: Fast Visualization of High-Dimensional Data

FVHD is a Python library for efficient visualization of high-dimensional data using force-directed graph layout algorithms. It provides an implementation of high-dimensional data visualization with neighbor-based force calculations.

## Features

- Exact neighbour search with scikit-learn, and approximate search with PyNNDescent for large data
- Force-directed graph layout optimization, on a parallel CPU kernel or a compiled GPU step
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

For large data, install the `fast` extra: `pip install "fvhd[fast]"`, or `uv sync --extra fast`. It adds [Numba](https://numba.pydata.org/) for the parallel CPU kernel and [PyNNDescent](https://github.com/lmcinnes/pynndescent) for approximate neighbour search. Without it FVHD works the same, only slower on large data.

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

With `rn_targets="unit"` or `kernel="cauchy"` the pairs need no distances, so there is no pool. The points are put in a random cyclic order once, and each epoch pairs every point with the points `s` places ahead of it and behind it, for `rn` evenly spaced shifts `s` from a random start. So every point has exactly `rn` partners in each direction, and no random index array is drawn or stored.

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
- `device`: `"cpu"` (default), `"cuda"`, `"mps"`, or `"auto"`, which picks one by the hardware and the size of the fit and records it in `device_`. See [Devices and speed](#devices-and-speed)
- `compile`: Run a compiled step: the Numba kernel on the CPU, `torch.compile` on a GPU (default: `None`, which decides by the device and the size of the fit). Ignored with an `optimizer`
- `n_jobs`: Threads for the neighbour search and the CPU kernel (default: -1, all cores; the kernel uses only the performance cores of Apple silicon)
- `knn_backend`: Neighbour search: `"auto"` (default), `"exact"` or `"nndescent"`. See [Neighbour search](#neighbour-search)
- `memory`: Folder or `joblib.Memory` that caches the neighbour search between fits (default: `None`)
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

## Neighbour search

`knn_backend="auto"` searches exactly, with scikit-learn, up to 100,000 points, and approximately above that, with PyNNDescent, when the `fast` extra is installed and supports the `metric`. Without it a large search warns and stays exact. `"exact"` and `"nndescent"` choose one.

PyNNDescent searches at least 30 neighbours, since fewer lower its recall, and rows it leaves short are searched exactly. With an integer `random_state` its graph repeats. Its first use compiles its code, which then stays cached on disk.

On the 814,255 images of EMNIST ByClass, reduced to 50 dimensions, the approximate graph took 5.5 s instead of 158 s and found 99.9% of the 8 nearest exact neighbours and 99.8% of the 32 nearest. `cf10` of the embedding was 0.723 with either.

A graph can be far less exact than that before the embedding suffers. With a share of the 32 exact neighbours of each point replaced by random points (60,000 points, 3 seeds), `cf10` was:

| Recall | 1.00 | 0.99 | 0.95 | 0.90 | 0.80 |
|---|---|---|---|---|---|
| MNIST | 0.964 | 0.964 | 0.962 | 0.959 | 0.949 |
| EMNIST | 0.672 | 0.671 | 0.665 | 0.659 | 0.642 |

Replacing them by the next nearest points instead gave the same within 0.007.

The search costs most in many dimensions, so reduce them first. `FVHD` can be the last step of a pipeline:

```python
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline

embedding = make_pipeline(PCA(50), FVHD()).fit_transform(X)
```

To search once for several fits of the same data, pass `memory`, a folder or a `joblib.Memory`, as in scikit-learn's pipelines. The cache is keyed on the data and on the search settings:

```python
fvhd = FVHD(memory="fvhd-cache")
```

## Devices and speed

After the neighbour search the fit runs on `device`. Only the graph, the start and the random pairs are copied there, and nothing is read back until the end, except the stress that `verbose` prints every 100 epochs.

`device="auto"` takes CUDA when there is a GPU. Otherwise it takes MPS for fits of at least 8 × 10⁸ points × epochs, such as 400,000 points over 2,000 epochs, where the GPU repays the time it takes to compile, and the CPU for smaller fits. Without the `fast` extra the CPU is slower, and MPS takes over from 10⁷. The default stays `"cpu"`, where the same `random_state` gives the same embedding. The fitted `device_` holds the choice.

### CPU

With the `fast` extra the CPU runs a parallel Numba kernel. Each thread computes the forces on its own points from a list of the edges each point takes part in, so no two threads write to the same point. `compile=None` uses it from 10⁷ points × epochs, such as 5,000 points over 2,000 epochs, where it overtakes PyTorch. It embeds in 2 or 3 dimensions; other `n_components` use PyTorch. Its first use after installing compiles it in about 1.3 s, and later processes load it from a cache. The same `random_state` gives the same embedding with any number of threads.

`n_jobs` sets the threads. On Apple silicon `n_jobs=-1` uses only the performance cores: every epoch waits for its slowest thread, and with the efficiency cores too, an epoch of 1,000,000 points took 7.5 ms instead of 6.4 ms.

### GPU

`compile` fuses each epoch into a few GPU kernels with `torch.compile`. The first fit in a process spends about 1.7 s on it, mostly importing the compiler, and each new data size or setting about 0.6 s more. So `compile=None` turns it on for `"mps"` only when points × epochs is at least 3 × 10⁸, for example 150,000 points over 2,000 epochs, or 10⁸ once the compiler is loaded (`torchvision` loads it, for example). Pass `compile=True` when fitting many times in one process. PyTorch keeps compiled kernels in a cache on disk, so sizes compiled before take less. If compiling fails, the fit warns and runs without it. It is off by default on `"cuda"`, where it is untested.

### Point order

From 100,000 points the fit numbers the points by reverse Cuthill–McKee on the neighbour graph, so that neighbours sit close together in memory, and returns the embedding in the input order. The positions of a point's neighbours are then mostly read from the cache. On EMNIST ByClass (814,255 points, 50 dimensions) the order takes 0.2 s and shortens a compiled MPS epoch from 1.33 to 0.80 ms and a CPU epoch by 7%. The whole embedding on MPS takes 6.2 s instead of 6.9 s, with `cf10` 0.724 instead of 0.723. On 10,000,000 points in 100 clusters (16 dimensions) it takes about 3 s and shortens a compiled MPS epoch from 80.8 to 19.5 ms.

### Speed

Milliseconds per epoch on an Apple M4 Max (10 performance and 4 efficiency cores) with the defaults (`nn=8`, `rn=2`, distance targets), from `python -m benchmarks speed`. Its random graphs have no locality, so the point order cannot help them:

| Device | Points | v0.2.0 | `compile=False` | `compile=True` |
|---|---|---|---|---|
| `mps` | 60,000 | 1.54 | 0.67 | 0.097 |
| `mps` | 1,000,000 | 20.7 | 5.7 | 1.74 |
| `mps` | 10,000,000 | – | 108 | 76 |
| `cpu` | 60,000 | 3.45 | 2.31 | 0.38 |
| `cpu` | 1,000,000 | 30.2 | 20.2 | 6.5 |

On the CPU `compile=True` is the Numba kernel. With 8 threads it takes 0.45 and 7.9 ms, against 2.87 and 32.7 ms for v0.2.0 on 8 threads.

Compiled epochs of the late phase take about a quarter longer on MPS and 15% longer on the CPU. A fit of MNIST takes 0.2 s compiled on `"mps"`, 1.45 s on `"mps"` without compiling, 1 s with the CPU kernel and 4.9 s with PyTorch on the CPU. With `rn_targets="unit"` or `kernel="cauchy"` the shifted pairs are picked inside the compiled step, so these fits take as long as with the defaults.

At its peak a fit without compiling, which keeps more temporary tensors, held 595 MiB on MPS for 1,000,000 points and 5.4 GiB for 10,000,000, about 600 bytes per point. 256 of them are the 32 candidate random partners of each point and their target distances, which `rn_targets="unit"` does not need. CUDA holds the same tensors, so 10,000,000 points should fit on a 16 GB GPU; the command below checks that. Velocities stay in float32: float16 would save 4 bytes per point, and a compiled epoch of 1,000,000 points took 1.42 ms instead of 1.52, within the spread between runs. Forces are only temporary.

On a GPU the forces on a point are added in a varying order, so a test compares devices by quality rather than by coordinates: on the digits, every device must reach the class purity and trustworthiness of the CPU within 0.01. CI runs on Ubuntu without a GPU, so the MPS and CUDA paths are tested only where one is present.

### CUDA

CUDA has not been measured: no NVIDIA GPU was available. On one, run

```bash
uv run python -m benchmarks speed --device cuda --points 60000 1000000 10000000
```

which also reports the peak memory from `torch.cuda.max_memory_allocated`.

### Beyond one GPU

This is a design only. At about 600 bytes per point, 100,000,000 points need about 60 GB. The points would be split into contiguous blocks of the point order above, one per GPU. Each GPU would keep the positions and velocities of its block, and compute the forces on its own points in the pull form of the CPU kernel, from the edges each point takes part in, so that no GPU writes to another's points. Each epoch, the GPUs would exchange positions with an all-gather of 8 bytes per point in 2 dimensions: 800 MB for 100,000,000 points, a few milliseconds over NVLink. The random pairs need it anyway, since their partners are anywhere. With the point order most neighbours of a block are in the block itself, so the late phase, which has no random pairs, could send only the positions that other blocks need.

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
