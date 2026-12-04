# Benchmarks

`python -m benchmarks` measures the embedding quality and speed of FVHD and of reference methods over several seeds. The reference methods are optional:

```bash
uv sync --group benchmark                            # UMAP, openTSNE, PaCMAP
uv sync --group benchmark --group benchmark-trimap   # TriMap too; needs a C++ compiler
```

## Running

This command produced the comparison in the README:

```bash
uv run python -m benchmarks run --datasets mnist emnist --methods fvhd umap opentsne \
  --out benchmarks/results/comparison.json --gallery wiki/images/fvhd-umap-tsne.png
```

- **Methods** are `name` or `name:option=value,...`, with the options passed to the constructor: `fvhd`, `pca`, `umap`, `opentsne`, `pacmap`, `trimap`. `--device` (default `auto`) applies to FVHD only, and `fvhd:device=cpu` overrides it.
- **Datasets:** `mnist`, `fmnist`, `emnist` (the balanced split), `digits`, `grid` (a flat 100 × 100 grid), `torus` (10,000 points on its surface), or `npz:<path>` for a file with an `X` array and an optional integer `y`. Data is shuffled, limited to `--max-samples` (60,000) and reduced to `--pca` (50) dimensions. `--download` fetches the image datasets, or `--data-root` points at a folder that has them.
- **Output:** `--seeds` (5) runs per method, written to a `.json` file and a `.md` table. `--plots <folder>` draws the first seed's embeddings one class per panel, Shepard diagrams and the R_NX / G_NN curves. `--gallery <file.png>` draws all methods side by side.

To compare a change with the baseline, run the same datasets and methods and report both files:

```bash
uv run python -m benchmarks run --datasets mnist emnist grid torus digits --methods fvhd pca \
  --out benchmark-results/my-change.json
uv run python -m benchmarks report benchmarks/results/d490bb6.json benchmark-results/my-change.json
```

Use the same device for both, and look at the spread: differences smaller than about one standard deviation are noise. Quality does not need a fast machine, but timings are only comparable on the same one.

## Timing epochs

```bash
uv run python -m benchmarks speed --device mps --points 60000 1000000 --out benchmark-results/speed.json
```

This fits random graphs (`nn=8`, 16 random features) and prints one row per size and `--compile` setting (`off`, `on` or both):

- `Setup [s]`: a 2-epoch fit without compiling, mostly the PCA start and the random-pair targets
- `Compile [s]`: how much longer the same fit takes compiled, after a small compiled fit has loaded the compiler. Sizes in PyTorch's on-disk cache of compiled kernels take almost nothing
- `Main [ms]`, `Late [ms]`: milliseconds per epoch of each phase, from the difference between fits of 100 and 600 epochs, median over `--repeats`
- `Peak [MiB]`: the most device memory held during a 30-epoch fit with both phases. On CUDA it comes from `torch.cuda.max_memory_allocated`. On MPS it is read after every operation, so it is left out for compiled fits, which run few operations

FVHD options go after `--options`, for example `--options rn_targets=unit`. Random graphs have no locality, so they show the slowest case; real graphs gain from the [point order](Performance.md#point-order).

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

The rank-based metrics (`Q_NX` to `cont15`) use 1,000 random query points (`--anchors`), each ranked against the whole dataset. Ranking only within a subsample is cheaper, but it changes what "k neighbours" means and gives higher `AUC R_NX` values. The numbers quoted in the first GitHub issues were computed that way, so do not compare them with these. Distance ties are broken by point index, as in the co-ranking matrix, and datasets are shuffled so that this cannot favour collapsed embeddings of class-sorted data.

Times are medians over the seeds, so they leave out the just-in-time compilation in the first run of some methods. `graph [s]` is the neighbour graph and `embed [s]` the rest; a dash means the method does not report its graph separately, so `embed [s]` includes it. FVHD builds its graph once per dataset and `nn` and reuses it for all seeds. The references run on the CPU with their default settings. UMAP is unseeded, because a fixed seed would limit it to one thread. TriMap gets an exact scikit-learn graph, because its own search with `annoy` returned a single neighbour per query when built from source on Apple silicon.

## Committed results

| File | Contents |
|---|---|
| [`comparison`](../benchmarks/results/comparison.md), [`comparison-cpu`](../benchmarks/results/comparison-cpu.md) | FVHD on MPS and on the CPU, UMAP and openTSNE, on MNIST and EMNIST, at `83c9f4d` |
| [`emnist-byclass`](../benchmarks/results/emnist-byclass.md), [`emnist-byclass-cpu`](../benchmarks/results/emnist-byclass-cpu.md) | The same methods on all 814,255 images of EMNIST ByClass, one seed |
| [`d490bb6`](../benchmarks/results/d490bb6.md) | The FVHD baseline: the defaults, unit targets, the Cauchy kernel and no late phase, plus PCA, on MNIST, EMNIST, the grid, the torus and the digits |
| [`5cf4bd6`](../benchmarks/results/5cf4bd6.md), [`1764c44`](../benchmarks/results/1764c44.md) | The same methods at earlier commits |
| [`f01872e`](../benchmarks/results/f01872e.md) | FVHD with the defaults of `f01872e`, plus PCA |
| [`v0.2.0`](../benchmarks/results/v0.2.0.md) | FVHD 0.2.0 without the late phase, with 100 late epochs (as in its `main.py`) and with its defaults, plus PCA |
| [`references`](../benchmarks/results/references.md) | UMAP, openTSNE, PaCMAP and TriMap on MNIST, EMNIST, the grid and the torus |

What each FVHD baseline changed:

- **`v0.2.0` → `f01872e`**, the fixes found by checking the code against the papers: every score on MNIST, EMNIST, the grid and the torus rose except EMNIST `spearman` (0.217 → 0.212), and the seeds vary much less. `cf10` rose from 0.872 to 0.966 on MNIST and from 0.510 to 0.672 on EMNIST, and `AUC R_NX` from 0.409 to 0.694 on the grid and from 0.248 to 0.608 on the torus. The graph of 60,000 points took 1.1 s instead of 8.4 s.
- **`f01872e` → `1764c44`**, [distance targets](Method.md#random-pair-targets): triplet accuracy rose on all five datasets and `cf10` stayed within 0.002. MNIST embedded in 1.5 s instead of 4.0 s, as the velocity cap no longer waits for the host.
- **`1764c44` → `5cf4bd6`**, the device engine with a compiled step: every score stayed within the seed spread, MNIST and EMNIST embedded in 0.2 s instead of 1.5 s on MPS, and the peak memory fell from 1.2 to 0.5 GiB per million points.
- **`5cf4bd6` → `d490bb6`**, approximate search, the Numba kernel, shifted random pairs and the point order: every score stayed within the seed spread, and the graph of MNIST took 0.8 s instead of 1.2 s.

To reproduce `d490bb6` (about 3 minutes on Apple silicon):

```bash
uv run python -m benchmarks run --datasets mnist emnist grid torus digits \
  --methods fvhd "fvhd:rn_targets=unit" "fvhd:kernel=cauchy" "fvhd:mutual_neighbors_epochs=None" pca \
  --out benchmarks/results/d490bb6.json
```

`emnist-byclass` has no loader of its own. It holds the training and test images of the ByClass split, scaled to [0, 1] and reduced with `PCA(n_components=50, random_state=0)`, saved as `X` (float32) and `y` in an `.npz` file and run with `--datasets npz:emnist-byclass.npz --max-samples 1000000 --seeds 1`.

`v0.2.0` comes from the harness at commit `65e16cb`, which added it to the v0.2.0 code: check that commit out in a separate worktree and run `uv run python -m benchmarks run`.

smallNORB and RCV-Reuters from the papers have no loader yet; convert them to `.npz` and use `npz:<path>`.
