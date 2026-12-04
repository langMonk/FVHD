import importlib.util
import warnings
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from sklearn.neighbors import NearestNeighbors

KnnBackend = Literal["auto", "exact", "nndescent"]
APPROXIMATE_AFTER = 100_000
MIN_NNDESCENT_SEARCH = 30
NNDESCENT_ALIASES = {"cityblock": "manhattan"}


def nndescent_installed() -> bool:
    return importlib.util.find_spec("pynndescent") is not None


def nndescent_metric(metric: str) -> str | None:
    if not nndescent_installed():
        return None
    from pynndescent.distances import named_distances

    name = NNDESCENT_ALIASES.get(metric, metric)
    return name if name in named_distances else None


def resolve_backend(backend: KnnBackend, n_points: int, metric: str) -> KnnBackend:
    if backend == "nndescent":
        if not nndescent_installed():
            raise ImportError("knn_backend='nndescent' needs pynndescent: pip install fvhd[fast]")
        if nndescent_metric(metric) is None:
            raise ValueError(f"knn_backend='nndescent' does not support metric={metric!r}")
        return backend
    if backend == "exact" or n_points <= APPROXIMATE_AFTER:
        return "exact"
    if nndescent_metric(metric) is not None:
        return "nndescent"
    if not nndescent_installed():
        warnings.warn(
            f"Exact neighbour search on {n_points:,} points is slow; "
            "pip install fvhd[fast] for approximate search",
            stacklevel=3,
        )
    return "exact"


def nearest_neighbors(
    X: NDArray,
    k: int,
    metric: str = "euclidean",
    backend: KnnBackend = "auto",
    n_jobs: int | None = -1,
    random_state: int | None = None,
) -> tuple[NDArray, NDArray]:
    """Indexes and distances of the k nearest neighbours of every point, excluding itself."""
    if resolve_backend(backend, len(X), metric) == "exact":
        return _exact(X, k, metric, n_jobs)
    return _nndescent(X, k, metric, n_jobs, random_state)


def _exact(X: NDArray, k: int, metric: str, n_jobs: int | None) -> tuple[NDArray, NDArray]:
    search = NearestNeighbors(n_neighbors=k, metric=metric, n_jobs=n_jobs).fit(X)
    distances, indexes = search.kneighbors()
    return indexes, distances


def _nndescent(
    X: NDArray, k: int, metric: str, n_jobs: int | None, random_state: int | None
) -> tuple[NDArray, NDArray]:
    from pynndescent import NNDescent

    search = NNDescent(
        X,
        n_neighbors=max(k, MIN_NNDESCENT_SEARCH) + 1,
        metric=nndescent_metric(metric),
        random_state=random_state,
        n_jobs=n_jobs,
    )
    indexes, distances = search.neighbor_graph
    is_self = indexes == np.arange(len(X))[:, None]
    unusable = is_self | (indexes < 0)
    order = np.argsort(unusable, axis=1, kind="stable")[:, :k]
    indexes = np.take_along_axis(indexes, order, axis=1)
    distances = np.take_along_axis(distances, order, axis=1)

    short = np.flatnonzero((np.take_along_axis(unusable, order, axis=1)).any(axis=1))
    if len(short):
        search = NearestNeighbors(n_neighbors=k + 1, metric=metric, n_jobs=n_jobs).fit(X)
        exact_distances, exact_indexes = search.kneighbors(X[short])
        keep = np.argsort(exact_indexes == short[:, None], axis=1, kind="stable")[:, :k]
        indexes[short] = np.take_along_axis(exact_indexes, keep, axis=1)
        distances[short] = np.take_along_axis(exact_distances, keep, axis=1)
    return indexes.astype(np.int64), distances
