# Benchmarks

Measures the embedding quality and speed of FVHD and of reference methods, over several seeds.

## Reproduce the baseline

```bash
uv run python -m benchmarks run --datasets mnist emnist grid torus digits \
  --methods fvhd "fvhd:rn_targets=unit" "fvhd:kernel=cauchy" "fvhd:mutual_neighbors_epochs=None" pca \
  --out benchmarks/results/d490bb6.json
```

This runs FVHD with its defaults, with the earlier unit targets, with the Cauchy kernel and without the late phase, plus PCA, on MNIST, EMNIST, a 2D grid, a torus and scikit-learn's digits, with 5 seeds each, and writes a `.json` and a `.md` file. It takes about 3 minutes on Apple silicon. Add `--download` the first time to fetch the image datasets, or point `--data-root` at a folder that already has them.

## Reproduce the v0.2.0 baseline

Run the harness from commit `65e16cb`, which added it to the v0.2.0 code. Its default methods are three settings of the late phase, plus PCA:

```bash
git worktree add ../fvhd-v0.2.0 65e16cb
cd ../fvhd-v0.2.0
uv run python -m benchmarks run --out benchmarks/results/v0.2.0.json
```

This takes about 4 minutes on Apple silicon.

## Compare a change with the baseline

```bash
uv run python -m benchmarks run --datasets mnist emnist grid torus digits --methods fvhd pca \
  --out benchmark-results/my-change.json
uv run python -m benchmarks report benchmarks/results/d490bb6.json benchmark-results/my-change.json
```

Use the same device for both, and look at the spread: differences smaller than about one standard deviation are noise. Quality does not need a fast machine, but timings are only comparable on the same one.

## Choose methods and data

```bash
uv run python -m benchmarks run \
  --datasets digits npz:my_data.npz \
  --methods fvhd:nn=3,c=0.05 "fvhd:nn=10" pca \
  --seeds 10 --plots benchmark-results/plots
```

- **Methods** are `name` or `name:option=value,...`, with the options passed to the constructor. Available: `fvhd`, `pca`, `umap`, `opentsne`, `pacmap`, `trimap`.
- **Datasets:** `mnist`, `fmnist`, `emnist`, `digits`, `grid`, `torus`, or `npz:<path>` for a file with an `X` array and an optional integer `y`. Data is shuffled, limited to `--max-samples` (60,000) and reduced to `--pca` (50) dimensions.
- **Plots:** embeddings with one class per panel, Shepard diagrams, and the R_NX / G_NN curves.

The reference methods are optional:

```bash
uv sync --group benchmark                            # UMAP, openTSNE, PaCMAP
uv sync --group benchmark --group benchmark-trimap   # TriMap too; needs a C++ compiler
```

## Time epochs on a device

```bash
uv run python -m benchmarks speed --device cuda --points 60000 1000000 10000000 --out benchmark-results/cuda.json
```

This fits random graphs of the given sizes (`nn=8`, 16 random features) and prints a table with one row per size and `--compile` setting (`off`, `on` or both):

- `Setup [s]`: a 2-epoch fit without compiling, which is mostly the PCA start and the random-pair targets
- `Compile [s]`: how much longer the same fit takes compiled, after a small compiled fit has loaded the compiler. Sizes in PyTorch's on-disk cache of compiled kernels take almost nothing
- `Main [ms]`, `Late [ms]`: milliseconds per epoch of each phase, from the difference between fits of 100 and 600 epochs, median over `--repeats`
- `Peak [MiB]`: the most device memory held during a 30-epoch fit with both phases. On CUDA it comes from `torch.cuda.max_memory_allocated`. On MPS it is read after every operation, so it is left out for compiled fits, which run few operations

Random graphs have no locality, so they show the slowest case. Real neighbour graphs gain from the point order that fits of 100,000 points or more use; see the [README](../README.md#devices-and-speed). FVHD options go after `--options`, for example `--options rn_targets=unit`.

## Metrics

All are "higher is better".

| Column | Meaning |
|---|---|
| `cf2`, `cf10`, `cf100` | Share of the k nearest embedded neighbours with the same class (ICCS 2020, Eq. 8). `cf`, the mean over k = 1–100, is in the JSON only |
| `Q_NX(15)` | Share of the 15 nearest original neighbours kept in the embedding |
| `AUC R_NX` | Neighbourhood agreement above chance, over all k with weight 1/k. 0 = random, 1 = perfect |
| `AUC G_NN` | Class purity gained (+) or lost (−) compared with the original space, same weighting |
| `trust15`, `cont15` | Trustworthiness and continuity |
| `triplet` | Share of random triplets whose distance order is kept: global structure. 0.5 = random |
| `spearman` | Rank correlation of random pair distances (the Shepard diagram) |

The rank-based metrics (`Q_NX` to `cont15`) use 1,000 random query points (`--anchors`), each ranked against the whole dataset. Ranking only within a subsample is cheaper, but it changes what "k neighbours" means and gives higher `AUC R_NX` values. The numbers quoted in the first GitHub issues were computed that way, so do not compare them with these.

Distance ties are broken by point index, as in the co-ranking matrix. Datasets are shuffled so that this cannot favour collapsed embeddings of class-sorted data.

## Timing

- Times are medians over the seeds, because the first run of some methods includes just-in-time compilation.
- `graph [s]` is the neighbour-graph time, `embed [s]` is the rest. A dash means the method does not report the graph separately, so `embed [s]` includes it.
- FVHD builds its own graph, once per dataset and `nn`, and reuses it for all seeds.
- The references run on the CPU with their default settings. UMAP is unseeded, because a fixed seed would limit it to one thread.
- TriMap gets an exact scikit-learn graph. Its own search uses `annoy`, which returned a single neighbour per query when built from source on Apple silicon.

## Committed results

- [`results/d490bb6.md`](results/d490bb6.md): the baseline, the same methods as `5cf4bd6` at commit `d490bb6`
- [`results/5cf4bd6.md`](results/5cf4bd6.md): the previous baseline, the same methods as `1764c44` at commit `5cf4bd6`
- [`results/1764c44.md`](results/1764c44.md): the previous baseline, FVHD with the defaults of commit `1764c44`, with `rn_targets="unit"` (the earlier defaults), with `kernel="cauchy"` and without the late phase, plus PCA
- [`results/f01872e.md`](results/f01872e.md): an earlier baseline, FVHD with the defaults of commit `f01872e`, plus PCA
- [`results/v0.2.0.md`](results/v0.2.0.md): FVHD 0.2.0 without the late phase, with 100 late epochs (as in `main.py`) and with the defaults, plus PCA
- [`results/references.md`](results/references.md): UMAP, openTSNE, PaCMAP, TriMap

At `f01872e`, compared with the defaults of v0.2.0, every FVHD score on MNIST, EMNIST, the grid and the torus is higher except EMNIST `spearman` (0.217 ± 0.027 → 0.212), and the seeds vary much less. `cf10` rises from 0.872 to 0.966 on MNIST and from 0.510 to 0.672 on EMNIST, and `AUC R_NX` from 0.409 to 0.694 on the grid and from 0.248 to 0.608 on the torus. Against v0.2.0 without the late phase, EMNIST keeps less global structure: `triplet` 0.601 → 0.590 and `spearman` 0.282 → 0.212. The neighbour graph of 60,000 points takes 1.1 s instead of 8.4 s, but the embedding takes longer on the images (3.8 → 4.0 and 4.1 s) and the torus (3.2 → 3.4 s). The v0.2.0 run has no digits.

At `1764c44`, the random pairs are pulled to their scaled distance in `X` instead of 1, and `c` is 2 instead of 0.1. Compared with `f01872e`, triplet accuracy rises on every dataset: from 0.611 to 0.632 on MNIST, from 0.590 to 0.617 on EMNIST, from 0.672 to 0.696 on the digits, from 0.939 to 0.976 on the grid and from 0.947 to 0.961 on the torus. `AUC R_NX` rises on all five, most on the grid (0.694 → 0.786) and the digits (0.336 → 0.375). `cf10` stays within 0.002, and `cf100` falls by 0.002 on MNIST and 0.007 on the digits. The embedding of MNIST takes 1.5 s instead of the 4.0 s of the `f01872e` run, which predates the velocity cap without a host sync; on the same machine, `main` before this change took 2.3 s. On the CPU of the same machine, MNIST takes 6.4 s instead of 7.3 s, or 6.1 s with `rn_targets="unit"`. The `fvhd:rn_targets=unit` rows reproduce the `f01872e` scores within the seed spread.

At `5cf4bd6`, the fit runs in a device engine that can compile its step. Every score on MNIST, EMNIST, the grid and the torus is within the seed spread of `1764c44`. On the digits, `cf10` with the defaults is 0.983 instead of 0.986; over 10 seeds on the CPU, where runs repeat exactly, it is 0.984 both before and after. MNIST and EMNIST embed in 0.2 s instead of 1.5 s: the harness loads the compiler with `torchvision`, so their fits compile. With `rn_targets="unit"` or the Cauchy kernel they take 0.4 s, as their fresh random pairs are drawn outside the compiled step. The grid, the torus and the digits are too small to compile by default and take about as long as before.

Milliseconds per epoch on `"mps"`, measured as in the [README](../README.md#devices-and-speed), with `0ae57b1` being `main` before the engine:

| Points | Phase | v0.2.0 | `0ae57b1` | `compile=False` | `compile=True` |
|---|---|---|---|---|---|
| 60,000 | main | 1.54 | 0.75 | 0.67 | 0.094 |
| 60,000 | late | 3.84 | 0.79 | 0.68 | 0.117 |
| 1,000,000 | main | 20.7 | 6.26 | 5.73 | 1.79 |
| 1,000,000 | late | 28.5 | 7.53 | 5.91 | 2.38 |

On the CPU an epoch takes 3.45, 3.10 and 2.34 ms at 60,000 points and 30.2, 26.1 and 18.3 ms at 1,000,000. The peak device memory of a fit fell from 1.2 GiB to 0.5 GiB per million points, partly because `X` (50 columns here) is no longer copied.

At `d490bb6`, the neighbour search can be approximate and cached, the CPU has a Numba kernel, random pairs without targets are cyclic shifts, and fits of 100,000 points or more renumber their points. Every score is within the seed spread of `5cf4bd6`. The neighbour graph of MNIST and EMNIST takes 0.8 s instead of 1.2 and 1.1 s, as the mutual filter compares neighbour lists instead of sorting all edges. With `rn_targets="unit"` or the Cauchy kernel, they embed in 0.2–0.3 s instead of 0.4 s, since the shifted pairs need no draw outside the compiled step.

On the CPU of the same machine an epoch with the defaults takes 0.38 ms at 60,000 points and 6.5 ms at 1,000,000 with the Numba kernel, against 2.31 and 20.2 ms with PyTorch and 3.45 and 30.2 ms with v0.2.0, measured with `python -m benchmarks speed`. MNIST embeds on the CPU in 1 s instead of 4.9 s.

## Not covered yet

smallNORB and RCV-Reuters from the papers have no loader; convert them to `.npz` and use `npz:<path>`.
