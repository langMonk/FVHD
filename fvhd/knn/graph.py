from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .base import GraphData
from .binary import read_graph


class Graph:
    """
    Represents a K-Nearest Neighbors graph.

    Attributes:
        indexes (Optional[NDArray]): Indices of neighbors for each data point.
        distances (Optional[NDArray]): Distances to neighbors for each data point.
    """

    def __init__(self, data: GraphData | None = None):
        """
        Initializes the Graph with optional data.

        Args:
            data (Optional[GraphData]): Initial graph data containing
            indexes and distances.
        """
        self.indexes: NDArray | None = data.indexes if data else None
        self.distances: NDArray | None = data.distances if data else None

    def get_neighbors(self, n: int) -> NDArray:
        """
        Retrieves the neighbors for the n-th data point.

        Args:
            n (int): Index of the data point.

        Returns:
            NDArray: Array of neighbor indices.

        Raises:
            ValueError: If the graph is not initialized.
        """
        if self.indexes is None:
            raise ValueError("Graph not initialized")
        return self.indexes[n]

    def load_binary(self, path: str | Path, nn_count: int) -> None:
        """
        Loads graph data from a binary file.

        Args:
            path (str | Path): Path to the binary file.
            nn_count (int): Number of nearest neighbors to load per point.

        Raises:
            ValueError: If the file is not a complete graph file or stores fewer
            than nn_count neighbors per point.
        """
        self.indexes, self.distances = read_graph(path, nn_count)

    def get_conflicting_neighbors(self, labels: pd.Series) -> pd.Series:
        """
        Identifies data points whose neighbors have different labels.

        Args:
            labels (pd.Series): Labels for each data point.

        Returns:
            pd.Series: Indices of data points with conflicting neighbors.

        Raises:
            ValueError: If the graph is not initialized.
        """
        if self.indexes is None:
            raise ValueError("Graph not initialized")

        label_array = labels.to_numpy()
        source_labels = label_array[np.arange(len(self.indexes))]
        neighbor_labels = label_array[self.indexes.astype(int)]

        conflicts = np.any(source_labels[:, np.newaxis] != neighbor_labels, axis=1)
        return pd.Series(np.where(conflicts)[0])
