# Parameters

Pass options as keyword arguments, or keep them in one object with `FVHD(config=FVHDConfig(...))`. The two cannot be combined.

## Layout

- `n_components`: Output dimensionality (default: 2)
- `nn`: Nearest neighbours of each point (default: 8)
- `rn`: Random partners of each point per epoch (default: 2)
- `rn_resample_every`: Epochs between new random partners (default: 1; `0` draws them once, as in the published method). Ignored with an `optimizer`, which keeps them fixed
- `c`: Weight of the random pairs (default: `None`, which picks 2 for `rn_targets="distance"`, 0.1 for `rn_targets="unit"` or with an `optimizer`, and 30 for `kernel="cauchy"`)
- `rn_targets`: Target distance of a random pair: `"distance"` (default), its distance in `X` scaled to a mean of 1, or `"unit"`, always 1 as in the published method. Ignored with `kernel="cauchy"`. See [Random-pair targets](Method.md#random-pair-targets)
- `kernel`: Force along the edges: `"stress"` (default) or the heavy-tailed `"cauchy"`. See [Cauchy kernel](Method.md#cauchy-kernel)
- `mutual_neighbors_epochs`: Length of the late phase, in epochs (default: 300; `None` turns it off). Ignored with an `optimizer`. See [Late phase](Method.md#late-phase)
- `mutual_helper_factor`: Size of the late-phase helper graph, in multiples of `nn` (default: 4)
- `shared_neighbors`: Weight each neighbour edge by the neighbours its two points share, counting this many per point (default: `None`, which turns it off; at least `nn`). See [Shared-neighbour weights](Method.md#shared-neighbour-weights)

## Optimisation

- `epochs`: Number of epochs (default: 2000)
- `eta`: Initial step size (default: 0.2)
- `schedule`: How the step size changes: `"linear"` decay to zero (default), `"cosine"`, `"constant"` or `"autoadapt"`. `"autoadapt"` was tuned for unit targets; with distance targets its step size stays at the maximum and never settles
- `velocity_limit`: Cap the speed of every point (default: `True`)
- `init`: Starting layout: `"pca"` (default), `"random"` or an array of shape `(N, n_components)`. See [Starting layout](#starting-layout)
- `random_state`: Seed for the start and the random partners (default: `None`, which follows `torch.manual_seed`)
- `optimizer`, `optimizer_kwargs`: A PyTorch optimizer class and its arguments, used instead of the force-directed step. See [Optimizer mode](Method.md#optimizer-mode)
- `autoadapt`: Deprecated; `True` selects `schedule="autoadapt"` and `False` selects `schedule="constant"`

## Neighbour search

- `metric`: Distance in `X` (default: `"euclidean"`). Distance targets support `euclidean`, `l2`, `minkowski` (with p = 2), `sqeuclidean`, `manhattan`, `l1`, `cityblock`, `chebyshev`, `cosine` and `precomputed`; with another metric, set `rn_targets="unit"`
- `knn_backend`: `"auto"` (default), `"exact"` or `"nndescent"`. See [Search](Neighbour-graphs.md#search)
- `memory`: Folder or `joblib.Memory` that caches the search between fits (default: `None`)
- `n_jobs`: Threads for the search and the CPU kernel (default: -1, all cores; the kernel uses only the performance cores of Apple silicon)

## Device

- `device`: `"cpu"` (default), `"cuda"`, `"mps"`, or `"auto"`, which picks one by the hardware and the size of the fit and records it in `device_`. See [Choosing a device](Performance.md#choosing-a-device)
- `compile`: Run a compiled step: the Numba kernel on the CPU, `torch.compile` on a GPU (default: `None`, which decides by the device and the size of the fit). Ignored with an `optimizer`
- `verbose`: Print the stress every 100 epochs (default: `True`)

## Behaviour

`FVHD` follows scikit-learn's estimator conventions: the constructor only stores parameters, and `fit` checks them. Like scikit-learn's `MDS` it has no `transform`, so in a pipeline it can only be the last step. `fit_transform` returns a NumPy array.

The same `random_state` gives the same embedding on the CPU, with any number of threads. On a GPU the start is the same too, but forces are summed in a varying order, so the result differs slightly between runs.

## Starting layout

`init="pca"` scales the first principal components to a standard deviation of 1 and adds a tiny random jitter, so that duplicate points do not start at the same position. If PCA is impossible, because the data is constant or has fewer columns than `n_components`, the start is random.

Every fit starts afresh. To continue from an earlier embedding, pass it as `init`:

```python
longer = FVHD(init=embedding, epochs=500).fit_transform(X)
```

## Choosing `nn` and `c`

The defaults were picked on MNIST, EMNIST, a 2D grid and a torus. `nn=5` keeps more global structure and raises `AUC R_NX`, but lowers class purity: `cf10` 0.952 on MNIST and 0.664 on EMNIST, against 0.964 and 0.674. With `rn_targets="unit"`, `c=0.1` suits the grid and the torus best, and `c` of 1–2 does better on EMNIST and the digits.

Fitting warns if the largest connected part of the neighbour graph holds less than 90% of the points. Parts that are not connected land arbitrarily relative to each other, so raise `nn`. The smallest `nn` that connects the graph is a lower limit, not a good choice: on the same data it scored below `nn=8`.
