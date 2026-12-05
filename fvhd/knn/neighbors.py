import numpy as np
from numpy.typing import NDArray

CHUNK_ELEMENTS = 2**24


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
    points = np.arange(len(indexes))
    mask = np.empty(indexes.shape, dtype=bool)
    rows_per_chunk = max(1, CHUNK_ELEMENTS // (indexes.shape[1] * helper.shape[1]))
    for start in range(0, len(indexes), rows_per_chunk):
        stop = start + rows_per_chunk
        their_lists = helper[indexes[start:stop]]
        mask[start:stop] = (their_lists == points[start:stop, None, None]).any(axis=2)
    return mask


def keep_mutual(indexes: NDArray, helper: NDArray | None = None) -> NDArray:
    return np.where(mutual_mask(indexes, helper), indexes, np.arange(len(indexes))[:, None])


def rank_weights(nn: int, decay: float) -> NDArray:
    """r^-decay for the r-th neighbour, scaled to a mean of 1."""
    weights = np.arange(1, nn + 1, dtype=np.float64) ** -decay
    return (weights / weights.mean()).astype(np.float32)


def shared_neighbor_weights(neighbors: NDArray, nn: int, k: int) -> NDArray:
    lists = np.hstack([np.arange(len(neighbors))[:, None], neighbors[:, :k]])
    size = lists.shape[1]
    rows_per_chunk = max(1, 2**24 // (nn * size * size))
    overlap = np.empty((len(lists), nn), dtype=np.float32)
    for start in range(0, len(lists), rows_per_chunk):
        stop = start + rows_per_chunk
        partners = lists[neighbors[start:stop, :nn]]
        matches = lists[start:stop, None, :, None] == partners[:, :, None, :]
        overlap[start:stop] = matches.sum(axis=(2, 3))
    jaccard = overlap / (2 * size - overlap)
    return jaccard / jaccard.mean()
