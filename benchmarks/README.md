# Benchmarks

Measures the embedding quality and speed of FVHD and of reference methods, over several seeds.

## Reproduce the v0.2.0 baseline

```bash
uv run python -m benchmarks run --out benchmarks/results/v0.2.0.json
```

This runs MNIST, EMNIST, a 2D grid and a torus with 5 seeds each, and writes a `.json` and a `.md` file. It takes about 4 minutes on Apple silicon. Add `--download` the first time to fetch the image datasets, or point `--data-root` at a folder that already has them.

## Compare a change with the baseline

```bash
uv run python -m benchmarks run --out benchmark-results/my-change.json
uv run python -m benchmarks report benchmarks/results/v0.2.0.json benchmark-results/my-change.json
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

- [`results/v0.2.0.md`](results/v0.2.0.md): FVHD 0.2.0 without the late phase, with 100 late epochs (as in `main.py`) and with the defaults, plus PCA
- [`results/references.md`](results/references.md): UMAP, openTSNE, PaCMAP, TriMap

## Not covered yet

smallNORB and RCV-Reuters from the papers have no loader; convert them to `.npz` and use `npz:<path>`. The kNN graph is cached in memory only, and an on-disk cache is planned with the pluggable kNN backends.
