# Neighbour graphs

## Search

`knn_backend="auto"` searches exactly, with scikit-learn, up to 100,000 points, and approximately above that, with PyNNDescent, when the `fast` extra is installed and supports the `metric`. Without it a large search warns and stays exact. `"exact"` and `"nndescent"` choose one.

PyNNDescent searches at least 30 neighbours, since fewer lower its recall, and rows it leaves short are searched exactly. With an integer `random_state` its graph repeats. Its first use compiles its code, which then stays cached on disk.

On the 814,255 images of EMNIST ByClass, reduced to 50 dimensions, the approximate graph took 5.5 s instead of 158 s and found 99.9% of the 8 nearest exact neighbours and 99.8% of the 32 nearest. `cf10` of the embedding was 0.723 with either. A graph can be far less exact before the embedding suffers. With a share of each point's 32 exact neighbours replaced by random points (60,000 points, 3 seeds), `cf10` was:

| Recall | 1.00 | 0.99 | 0.95 | 0.90 | 0.80 |
|---|---|---|---|---|---|
| MNIST | 0.964 | 0.964 | 0.962 | 0.959 | 0.949 |
| EMNIST | 0.672 | 0.671 | 0.665 | 0.659 | 0.642 |

Replacing them by the next nearest points instead gave the same within 0.007.

The search costs most in many dimensions, so reduce them first:

```python
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline

embedding = make_pipeline(PCA(50), FVHD()).fit_transform(X)
```

To search once for several fits of the same data, pass `memory`, a folder or a `joblib.Memory`, as in scikit-learn's pipelines. The cache is keyed on the data and on the search settings.

## Precomputed graphs

`fit_transform` takes a graph instead of searching, as a `Graph` or as an integer array `nn_idx` of shape `(N, k)`. Graphs never include the point itself: self entries are removed, and every point needs at least `nn` other neighbours. For the full [late-phase](Method.md#late-phase) filter a graph needs `nn * mutual_helper_factor` columns, 32 with the defaults.

```python
import pandas as pd
from fvhd.knn import Graph, NeighborConfig, NeighborGenerator

generator = NeighborGenerator(df=pd.DataFrame(X), config=NeighborConfig(metric="euclidean"))
graph, mutual = generator.run(nn=32)
embedding = FVHD().fit_transform(X, graph=graph)
```

The graph can be saved once and reloaded for later fits. `nn_count` may be smaller than the number of stored neighbours, and then the nearest ones are loaded. Files that are truncated or have rows of different lengths are rejected.

```python
generator.save_binary("graph.bin")

graph = Graph()
graph.load_binary("graph.bin", nn_count=32)
```

The graph is enough to fit without the data, which then never has to fit in memory, as long as the start and the random pairs do not need `X`. `kernel="cauchy"` works without `X` too.

```python
embedding = FVHD(init="random", rn_targets="unit").fit_transform(None, graph=graph)
```

## File format

The layout is the one [viskit](https://github.com/langMonk/viskit) loads, with little-endian values and no padding:

| Part | Content |
|---|---|
| Header | ASCII text `<points>;<neighbours per point>;8`, then a newline |
| Magic number | `0x01020304` as a 64-bit integer |
| Edges | For each point in order, for each neighbour from nearest to farthest: its index (int64) and distance (float32) |
