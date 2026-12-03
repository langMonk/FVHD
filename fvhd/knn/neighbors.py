import numpy as np
from numpy.typing import NDArray


def usable_neighbors(indexes: NDArray) -> int:
    return int((indexes != np.arange(len(indexes))[:, None]).sum(axis=1).min())


def drop_self(indexes: NDArray, k: int) -> NDArray:
    is_self = indexes == np.arange(len(indexes))[:, None]
    if usable_neighbors(indexes) < k:
        raise ValueError(f"Every point needs at least {k} neighbors besides itself")
    self_last = np.argsort(is_self, axis=1, kind="stable")
    return np.take_along_axis(indexes, self_last, axis=1)[:, :k]


def mutual_mask(indexes: NDArray, helper: NDArray | None = None) -> NDArray:
    helper = indexes if helper is None else helper
    n_points = len(indexes)
    points = np.arange(n_points, dtype=np.int64)[:, None]
    helper_edges = points * n_points + helper.astype(np.int64)
    reversed_edges = indexes.astype(np.int64) * n_points + points
    return np.isin(reversed_edges, helper_edges, kind="sort")


def keep_mutual(indexes: NDArray, helper: NDArray | None = None) -> NDArray:
    return np.where(mutual_mask(indexes, helper), indexes, np.arange(len(indexes))[:, None])
