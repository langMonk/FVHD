import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components


def largest_component_share(indexes: NDArray) -> float:
    n_points, k = indexes.shape
    points = np.repeat(np.arange(n_points), k)
    edges = np.ones(n_points * k, dtype=bool)
    graph = coo_array((edges, (points, indexes.ravel())), shape=(n_points, n_points))
    _, component = connected_components(graph, directed=False)
    return float(np.max(np.bincount(component)) / n_points)


def smallest_connected_k(indexes: NDArray, coverage: float) -> int | None:
    for k in range(1, indexes.shape[1] + 1):
        if largest_component_share(indexes[:, :k]) >= coverage:
            return k
    return None
