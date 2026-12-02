import numpy as np
from numpy.typing import NDArray


def drop_self(indexes: NDArray, k: int) -> NDArray:
    is_self = indexes == np.arange(len(indexes))[:, None]
    if ((~is_self).sum(axis=1) < k).any():
        raise ValueError(f"Every point needs at least {k} neighbors besides itself")
    self_last = np.argsort(is_self, axis=1, kind="stable")
    return np.take_along_axis(indexes, self_last, axis=1)[:, :k]


def mutual_mask(indexes: NDArray) -> NDArray:
    n_points = len(indexes)
    points = np.arange(n_points, dtype=np.int64)[:, None]
    neighbors = indexes.astype(np.int64)
    edges = points * n_points + neighbors
    reversed_edges = neighbors * n_points + points
    return np.isin(reversed_edges, edges, kind="sort")


def keep_mutual(indexes: NDArray) -> NDArray:
    return np.where(mutual_mask(indexes), indexes, np.arange(len(indexes))[:, None])
