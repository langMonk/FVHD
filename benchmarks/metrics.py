"""
Embedding quality metrics used in the FVHD papers, plus global-structure scores.

Rank-based metrics need the rank of every point relative to a query point, which is
O(N^2) over the full dataset. They are therefore evaluated for a random sample of
``anchors`` query points, each ranked against *all* N points. This is an unbiased
estimate of the full metric, unlike ranking within a subsample, which changes what
"the k nearest neighbours" means.

Ties are broken by point index, as in the definition of the co-ranking matrix. Datasets
must therefore not be sorted by label; ``benchmarks.datasets`` shuffles them.
"""

from dataclasses import dataclass, field

import numpy as np
import torch
from numpy.typing import NDArray
from scipy.stats import spearmanr
from sklearn.neighbors import NearestNeighbors

PURITY_KS = (2, 10, 100)
PURITY_MAX_K = 100
TRUST_KS = (15, 50)
PRESERVATION_K = 15
ANCHOR_BATCH = 64
HD_RANK_CACHE_BYTES = 2 * 1024**3


def drop_self(indices: NDArray, k: int) -> NDArray:
    """
    Remove each row's own index from a kNN result and keep the first ``k`` entries.

    Self is matched by index, because with duplicated points it is not always in
    column 0 and may be missing from the row altogether.
    """
    keep = indices != np.arange(len(indices))[:, None]
    keep[keep.all(axis=1), -1] = False
    return indices[keep].reshape(len(indices), -1)[:, :k]


def embedding_neighbors(embedding: NDArray, k: int) -> NDArray:
    """Exact k nearest neighbours in the embedding, without self."""
    search = NearestNeighbors(n_neighbors=k + 1, n_jobs=-1).fit(embedding)
    return drop_self(search.kneighbors(embedding, return_distance=False), k)


def class_purity(neighbors: NDArray, labels: NDArray) -> NDArray:
    """
    Neighbour hit cf_k for k = 1..K (Eq. 8 in ICCS 2020).

    Returns an array whose entry ``k - 1`` is the mean fraction of the k nearest
    embedded neighbours that share the query point's class.
    """
    same = (labels[neighbors] == labels[:, None]).mean(axis=0)
    return np.cumsum(same) / np.arange(1, neighbors.shape[1] + 1)


def _ranks(points: torch.Tensor, queries: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Rank all points by distance to each query point, with self at rank 0.

    Returns ``(order, rank)``: ``order[q, r]`` is the point at rank r and
    ``rank[q, j]`` is the rank of point j.
    """
    distances = torch.cdist(points[queries], points, compute_mode="donot_use_mm_for_euclid_dist")
    distances[torch.arange(len(queries)), queries] = -1.0
    order = distances.argsort(dim=1, stable=True)
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(points.shape[0]).expand_as(order))
    return order, rank


def _log_auc(curve: NDArray) -> float:
    """Area under a curve over k = 1..len(curve), with weights 1/k."""
    weights = 1.0 / np.arange(1, len(curve) + 1)
    return float((curve * weights).sum() / weights.sum())


@dataclass
class Evaluation:
    """Scalar scores and the curves behind them."""

    scores: dict[str, float]
    r_nx: NDArray
    g_nn: NDArray | None
    shepard: tuple[NDArray, NDArray]


@dataclass
class Evaluator:
    """
    Scores embeddings of one dataset. High-dimensional ranks are reused between calls.

    Attributes:
        X: High-dimensional data (N x D), the space the kNN graph was built in.
        labels: Class labels, or None to skip class-based metrics.
        anchors: Number of query points for the rank-based metrics.
        pairs: Number of random pairs/triplets for the global metrics.
        seed: Seed for choosing anchors, pairs and triplets.
    """

    X: NDArray
    labels: NDArray | None = None
    anchors: int = 1000
    pairs: int = 200_000
    seed: int = 0
    _hd_cache: dict[int, torch.Tensor] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        n = len(self.X)
        self._points = torch.as_tensor(np.asarray(self.X), dtype=torch.float64)
        self._anchors = torch.as_tensor(rng.choice(n, min(self.anchors, n), replace=False))
        self._cache_ranks = len(self._anchors) * n * 4 <= HD_RANK_CACHE_BYTES

        triplets = rng.integers(0, n, (self.pairs, 3))
        distinct = (
            (triplets[:, 0] != triplets[:, 1])
            & (triplets[:, 0] != triplets[:, 2])
            & (triplets[:, 1] != triplets[:, 2])
        )
        self._triplets = triplets[distinct]
        self._hd_near, self._hd_far = self._triplet_distances(np.asarray(self.X))

    def __call__(self, embedding: NDArray) -> Evaluation:
        """Score an embedding (N x n_components)."""
        embedding = np.asarray(embedding, dtype=np.float64)
        if embedding.shape[0] != len(self.X):
            raise ValueError(f"Expected {len(self.X)} points, got {embedding.shape[0]}")
        if not np.isfinite(embedding).all():
            raise ValueError("Embedding contains NaN or infinite values")

        scores: dict[str, float] = {}
        if self.labels is not None:
            max_k = min(PURITY_MAX_K, len(self.X) - 1)
            purity = class_purity(embedding_neighbors(embedding, max_k), self.labels)
            scores |= {f"cf{k}": float(purity[k - 1]) for k in PURITY_KS if k <= max_k}
            scores["cf"] = float(purity.mean())

        rank_scores, r_nx, g_nn = self._rank_metrics(embedding)
        scores |= rank_scores

        ld_near, ld_far = self._triplet_distances(embedding)
        agree = (ld_near < ld_far) == (self._hd_near < self._hd_far)
        scores["triplet"] = float(agree.mean())
        if np.ptp(ld_near) > 0:
            scores["spearman"] = float(spearmanr(self._hd_near, ld_near)[0])
        else:
            scores["spearman"] = 0.0
        return Evaluation(scores, r_nx, g_nn, (self._hd_near, ld_near))

    def _triplet_distances(self, points: NDArray) -> tuple[NDArray, NDArray]:
        i, j, k = self._triplets.T
        return (
            np.linalg.norm(points[i] - points[j], axis=1),
            np.linalg.norm(points[i] - points[k], axis=1),
        )

    def _hd_ranks(self, start: int, queries: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if start in self._hd_cache:
            rank = self._hd_cache[start].long()
            order = torch.empty_like(rank)
            order.scatter_(1, rank, torch.arange(len(self.X)).expand_as(rank))
            return order, rank
        order, rank = _ranks(self._points, queries)
        if self._cache_ranks:
            self._hd_cache[start] = rank.int()
        return order, rank

    def _rank_metrics(self, embedding: NDArray) -> tuple[dict[str, float], NDArray, NDArray | None]:
        n = len(self.X)
        m = len(self._anchors)
        points = torch.as_tensor(embedding)
        labels = None if self.labels is None else torch.as_tensor(np.asarray(self.labels))
        trust_ks = [k for k in TRUST_KS if 2 * n - 3 * k - 1 > 0 and k < n / 2]

        # shared[k] = number of (anchor, j) pairs inside both k-neighbourhoods but not k-1
        shared = torch.zeros(n, dtype=torch.int64)
        gain = torch.zeros(n - 1, dtype=torch.int64)
        intrusion = dict.fromkeys(trust_ks, 0)
        extrusion = dict.fromkeys(trust_ks, 0)

        for start in range(0, m, ANCHOR_BATCH):
            queries = self._anchors[start : start + ANCHOR_BATCH]
            hd_order, hd_rank = self._hd_ranks(start, queries)
            ld_order, ld_rank = _ranks(points, queries)

            shared += torch.bincount(torch.maximum(hd_rank, ld_rank).flatten(), minlength=n)
            for k in trust_ks:
                # Neighbours in one space only, weighted by how far off they are in the other
                near_hd = (hd_rank >= 1) & (hd_rank <= k)
                near_ld = (ld_rank >= 1) & (ld_rank <= k)
                intrusion[k] += int((hd_rank - k).clamp(min=0)[near_ld].sum())
                extrusion[k] += int((ld_rank - k).clamp(min=0)[near_hd].sum())
            if labels is not None:
                own = labels[queries][:, None]
                gain += (labels[ld_order[:, 1:]] == own).sum(dim=0)
                gain -= (labels[hd_order[:, 1:]] == own).sum(dim=0)

        # Rank 0 holds only self, so the neighbourhood of size k covers ranks 1..k
        k = np.arange(1, n - 1)
        q_nx = shared[1:].cumsum(0).numpy()[: n - 2] / (k * m)
        r_nx = ((n - 1) * q_nx - k) / (n - 1 - k)

        scores = {"auc_rnx": _log_auc(r_nx)}
        if PRESERVATION_K <= len(q_nx):
            scores[f"qnx{PRESERVATION_K}"] = float(q_nx[PRESERVATION_K - 1])
        for t in trust_ks:
            scale = 2.0 / (m * t * (2 * n - 3 * t - 1))
            scores[f"trust{t}"] = 1.0 - scale * intrusion[t]
            scores[f"cont{t}"] = 1.0 - scale * extrusion[t]

        g_nn = None
        if labels is not None:
            g_nn = gain.cumsum(0).numpy()[: n - 2] / (k * m)
            scores["auc_gnn"] = _log_auc(g_nn)
        return scores, r_nx, g_nn
