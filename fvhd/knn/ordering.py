import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_array
from scipy.sparse.csgraph import reverse_cuthill_mckee

REORDER_AFTER = 100_000


class Relabelling:
    """Numbers the points so that graph neighbours sit close together in memory, so that
    gathering their positions hits the cache. Uses reverse Cuthill-McKee."""

    def __init__(self, neighbors: NDArray) -> None:
        n_points, k = neighbors.shape
        points = np.repeat(np.arange(n_points), k)
        edges = np.ones(n_points * k, dtype=np.int8)
        graph = coo_array((edges, (points, neighbors.ravel())), shape=(n_points, n_points))
        graph = graph.tocsr()
        self.order = reverse_cuthill_mckee(graph + graph.T, symmetric_mode=True).astype(np.int64)
        self.rank = np.empty_like(self.order)
        self.rank[self.order] = np.arange(n_points)

    def rows(self, values: NDArray) -> NDArray:
        return values[self.order]

    def graph(self, indexes: NDArray) -> NDArray:
        return self.rank[indexes[self.order]]

    def restore(self, embedding: NDArray) -> NDArray:
        return embedding[self.rank]
