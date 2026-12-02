import numpy as np
from numpy.typing import NDArray


def drop_self(indexes: NDArray, k: int) -> NDArray:
    is_self = indexes == np.arange(len(indexes))[:, None]
    if ((~is_self).sum(axis=1) < k).any():
        raise ValueError(f"Every point needs at least {k} neighbors besides itself")
    self_last = np.argsort(is_self, axis=1, kind="stable")
    return np.take_along_axis(indexes, self_last, axis=1)[:, :k]
