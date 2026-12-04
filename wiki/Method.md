# Method

FVHD embeds a nearest-neighbour graph. Every epoch, each point is pulled toward its `nn` nearest neighbours and pulled or pushed toward `rn` random partners, so an epoch costs O(N · (nn + rn)). The method is described in the ICCS 2020 and ICCS 2023 papers listed in the [README](../README.md#references). This page explains where the implementation goes further, and the benchmark evidence for each choice.

## Forces

Without an optimizer, the forces follow the gradient of the stress

```
stress = sum over neighbour pairs of d² + c * sum over random pairs of (t - d)²
```

where `d` is a distance in the embedding and `t` is the target distance of a random pair. Each point's velocity becomes `0.9 * velocity - 0.3 * force` and the point moves by `eta * velocity`, with `eta` set by `schedule`. With `velocity_limit` the speed is capped at 1 and damped by 5% every epoch.

## Random-pair targets

In the published method every random pair is pulled to distance 1, so the layout of the clusters ignores how far apart they are in `X`. With `rn_targets="distance"`, the default, the target is the pair's distance in `X` divided by the mean distance of random pairs, so the targets still average 1. The neighbour graph stays binary.

Each point gets a pool of 32 random partners when the fit starts, with their distances computed once (256 bytes per point). Every epoch draws `rn` columns of the pool. Partners passed as `rn_idx`, or drawn once with `rn_resample_every=0`, get their distances directly. With `rn_targets="unit"` or `kernel="cauchy"` no distances are needed, so there is no pool: the points are put in a random cyclic order once, and each epoch pairs every point with the points `s` places ahead of it and behind it, for `rn` evenly spaced shifts `s` from a random start.

From unit targets with `c=0.1` to the defaults (5 seeds):

| | `cf10` | `cf100` | `Q_NX(15)` | `AUC R_NX` | `triplet` | `spearman` |
|---|---|---|---|---|---|---|
| MNIST | 0.966 → 0.964 | 0.962 → 0.959 | 0.218 → 0.229 | 0.247 → 0.261 | 0.610 → 0.632 | 0.302 → 0.400 |
| EMNIST | 0.672 → 0.674 | 0.617 → 0.621 | 0.239 → 0.247 | 0.210 → 0.225 | 0.590 → 0.617 | 0.213 → 0.340 |
| Digits | 0.986 → 0.986 | 0.941 → 0.934 | 0.390 → 0.446 | 0.339 → 0.375 | 0.672 → 0.696 | 0.486 → 0.556 |
| Grid | – | – | 0.687 → 0.790 | 0.694 → 0.786 | 0.939 → 0.976 | 0.973 → 0.995 |
| Torus | – | – | 0.643 → 0.640 | 0.607 → 0.619 | 0.947 → 0.961 | 0.984 → 0.991 |

Global structure (`triplet`, `spearman`) and `AUC R_NX` rise on every dataset. `cf10` changes by at most 0.002, and `cf100` falls by up to 0.007, on the digits, where its spread over seeds is 0.010. The fit takes about 8% longer.

Alternatives that did not win (3 seeds unless noted):

- **`c`:** 1 keeps the most class purity on EMNIST (`cf10` 0.681) but gains less triplet accuracy (+0.015 on MNIST); 3 gains more (+0.029) but lowers EMNIST `cf10` to 0.663.
- **Two or three target levels** from quantiles of the distances kept slightly more class purity on EMNIST, but less global structure on four datasets, most on the grid (`AUC R_NX` 0.745 and 0.764 against 0.787).
- **Pool size:** 16 and 64 partners scored like 32, and 8 lowered MNIST `cf10` by 0.003. New partners every epoch scored like a pool (1 seed), but their distances cost 0.3–0.6 ms per epoch on MPS.
- **Mid-near pairs**, PaCMAP's third edge type, left triplet accuracy unchanged with unit targets (1 seed).
- **`nn=5`, `rn=3` or 150 late epochs** raise triplet accuracy further but lower `cf10` on MNIST and EMNIST by 0.004–0.013.

## Late phase

For the last `mutual_neighbors_epochs` epochs (300 by default) the random pairs are off, and only mutual neighbours attract, with a force of constant size whatever their distance. A neighbour counts as mutual if the point is among its `nn * mutual_helper_factor` nearest neighbours (32 by default). A graph you pass needs that many columns for the full filter; with fewer, the filter uses the columns it has. In the mutual graph, which has the shape of the neighbour graph, a neighbour that is not mutual is replaced by the point's own index and exerts no force.

The phase sharpens the classes at the cost of global structure (5 seeds):

| | `cf10` | `triplet` |
|---|---|---|
| MNIST | 0.669 → 0.964 | 0.691 → 0.632 |
| EMNIST | 0.171 → 0.674 | 0.667 → 0.617 |

Without it, FVHD keeps about as much global structure as PCA (triplet accuracy 0.690 on MNIST and 0.674 on EMNIST), so set `mutual_neighbors_epochs=None` when that matters more than the classes.

Why it works this way:

- **The force is the gradient of the Euclidean distance**, not of the L1 norm that ICCS 2023 describes. A true Manhattan force and a Huber-like force both scored lower on MNIST, EMNIST and the torus, and higher only on the grid. Many points move at the speed cap here, so the decaying step size sets how far they move; 600 late epochs scored like 300.
- **The filter keeps the edges whose points list each other.** viskit's `Reverse` generator does the opposite: it keeps the one-sided edges, unless all of a point's edges are mutual. That lowered `cf10` from 0.964 to 0.935 on MNIST, from 0.674 to 0.604 on EMNIST and from 0.985 to 0.969 on the digits, below a late phase on the unfiltered graph (0.959, 0.643, 0.982), and raised triplet accuracy by at most 0.007 (3 seeds).

## Cauchy kernel

`kernel="cauchy"` replaces the stress with heavy-tailed terms in the style of Neg-t-SNE, against the crowding that both ICCS papers describe:

```
loss = 2 * sum over neighbour pairs of log(1 + d²/2) + c * 2 * sum over random pairs of log(1 + 1/(1 + d²))
```

Near 0 the neighbour pull equals that of the stress, but it peaks at 0.71 at distance √2 and then fades as 1/d. The push between random pairs stays finite at distance 0 and fades as 1/d³. There are no targets, so `rn_targets` does not apply, and `c` defaults to 30. The late phase is unchanged. The cost stays O(N), and the fit takes about 12% longer.

From the default stress to the Cauchy kernel (5 seeds):

| | `cf10` | `cf100` | `Q_NX(15)` | `AUC R_NX` | `triplet` | `spearman` |
|---|---|---|---|---|---|---|
| MNIST | 0.964 → 0.966 | 0.959 → 0.964 | 0.229 → 0.250 | 0.261 → 0.271 | 0.632 → 0.619 | 0.400 → 0.323 |
| EMNIST | 0.674 → 0.679 | 0.621 → 0.621 | 0.247 → 0.249 | 0.225 → 0.226 | 0.617 → 0.592 | 0.340 → 0.251 |
| Digits | 0.986 → 0.984 | 0.934 → 0.941 | 0.446 → 0.438 | 0.375 → 0.369 | 0.696 → 0.685 | 0.556 → 0.509 |
| Grid | – | – | 0.790 → 0.751 | 0.786 → 0.769 | 0.976 → 0.971 | 0.995 → 0.993 |
| Torus | – | – | 0.640 → 0.644 | 0.619 → 0.620 | 0.961 → 0.939 | 0.991 → 0.976 |

The kernel keeps a little more class purity, and on MNIST more of each neighbourhood. The stress keeps much more global structure, scores higher on the grid and the digits and is faster, so it stays the default.

Ways to use the kernel that scored lower (1–3 seeds):

- **Without the late phase:** MNIST `cf10` 0.955 and EMNIST 0.565, against 0.966 and 0.679.
- **The kernel's own pull in the late phase** instead of the constant one: MNIST `cf10` 0.961, EMNIST 0.595.
- **Stress first, kernel for the last 800 epochs:** grid `AUC R_NX` 0.599, torus triplet accuracy 0.818.
- **Smaller `c`:** 10 keeps more of the torus (triplet 0.952 against 0.938) but less of the grid (`AUC R_NX` 0.746 against 0.769); 2 is too weak (digits triplet 0.650).
- **Distance-weighted push**, each random pair pushed in proportion to its target, lowered the grid's `AUC R_NX` to 0.729. Adding the stress of the random pairs, with targets scaled to the embedding, raised MNIST triplet accuracy to 0.637 but EMNIST only to 0.608, needed a weight of its own and was 20% slower.

## Shared-neighbour weights

With `shared_neighbors=15`, each neighbour edge is weighted by the Jaccard overlap of its two points' neighbourhoods, each the point and its 15 nearest neighbours. The weights are scaled to a mean of 1, so edges inside dense groups pull harder and edges that bridge two groups pull less. They apply in both phases and with an optimizer. When FVHD searches the neighbours itself it finds at least 15; a graph you pass with fewer columns gives weights from the columns it has. They take about 0.1 s for 60,000 points.

In the default mode (5 seeds) the weights keep more of each neighbourhood and some global structure on the images, at a cost in class purity over large neighbourhoods:

| | `Q_NX(15)` | `AUC R_NX` | `triplet` | `cf100` |
|---|---|---|---|---|
| MNIST | 0.231 → 0.284 | 0.262 → 0.295 | 0.632 → 0.647 | 0.959 → 0.943 |
| EMNIST | 0.246 → 0.285 | 0.225 → 0.243 | 0.617 → 0.631 | 0.621 → 0.584 |
| Digits | 0.447 → 0.478 | 0.374 → 0.392 | 0.695 → 0.703 | 0.934 → 0.912 |
| Grid | 0.789 → 0.747 | 0.786 → 0.771 | 0.976 → 0.978 | – |
| Torus | 0.638 → 0.645 | 0.619 → 0.618 | 0.961 → 0.963 | – |

With Adam (`lr=0.1`, 3 seeds) they help more: `cf10` rises from 0.864 to 0.903 on MNIST, from 0.246 to 0.314 on EMNIST and from 0.964 to 0.976 on the digits. The option is off by default, because it was tested on these five datasets only and it adds weights to the binary graph of the published method.

UMAP-style weights, the fuzzy union of membership strengths from 15-neighbour distances, were compared too (3 seeds). They lost less class purity than the Jaccard weights (EMNIST `cf100` 0.612 against 0.584) but gained less (MNIST `Q_NX(15)` 0.255 against 0.282). Against Jaccard weights raised to the power 0.5, which land at almost the same point, they scored 0.008–0.019 higher in `AUC R_NX` on the images and the torus, but lower in `Q_NX(15)` on the grid (0.737 against 0.763) and the torus (0.619 against 0.644). They also need the neighbour distances, so FVHD offers only the Jaccard weights.

## Optimizer mode

With `optimizer=torch.optim.Adam`, or any other optimizer class, autograd minimises the same stress, or the Cauchy loss. The optimizer gets `stress / (2 * nn)`, so a plain SGD step moves each point by `lr * force / nn`, whatever the number of points. Start with `lr=0.1` for SGD and Adam: SGD at `lr=1` diverged on every benchmark dataset, and `fit` raises an error when that happens.

The random pairs stay fixed, and `schedule` and the late phase do not apply. Without the late phase to sharpen the classes again, `c` defaults to 0.1 even with distance targets: with `c=2`, Adam lowered MNIST `cf10` to 0.629.

Prefer the default mode. It gave clearly better class purity than Adam or SGD on MNIST and EMNIST, and higher `AUC R_NX` on every benchmark dataset except the small digits set. The Cauchy kernel suits Adam better than the stress does (MNIST `cf10` 0.950 against 0.865, 1 seed), but still stays below the 0.964 of the default mode.
