from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from .base import GraphData
from .binary import write_graph
from .graph import Graph
from .neighbors import keep_mutual
from .search import KnnBackend, nearest_neighbors


@dataclass
class NeighborConfig:
    """Configuration for neighbor generation."""

    metric: str = "euclidean"
    n_jobs: int = -1
    backend: KnnBackend = "auto"


class NeighborGenerator:
    """
    Generates K-Nearest Neighbors graphs and mutual neighbor graphs.
    """

    def __init__(self, df: pd.DataFrame, config: NeighborConfig):
        """
        Initialize the generator.

        Args:
            df (pd.DataFrame): Input data.
            config (NeighborConfig): Configuration for nearest neighbors search.
        """
        self.config = config
        self._process_input_data(df)
        self.indexes: NDArray | None = None
        self.distances: NDArray | None = None
        self.nn: int | None = None

    def _process_input_data(self, df: pd.DataFrame) -> None:
        self.X = df.to_numpy(dtype="float32")
        self.N = len(df)

    def run(self, nn: int = 100) -> tuple[Graph, Graph]:
        """
        Computes the nearest neighbor and mutual neighbor graphs.

        Args:
            nn (int): Number of nearest neighbors.

        Returns:
            Tuple[Graph, Graph]: The standard KNN graph and the mutual KNN graph.
        """
        self.nn = nn
        config = self.config
        self.indexes, self.distances = nearest_neighbors(
            self.X, nn, config.metric, config.backend, config.n_jobs
        )

        mutual_indexes = keep_mutual(self.indexes)
        mutual_distances = np.where(mutual_indexes == self.indexes, self.distances, 0)
        return Graph(GraphData(indexes=self.indexes, distances=self.distances)), Graph(
            GraphData(indexes=mutual_indexes, distances=mutual_distances)
        )

    def save_binary(self, path: str | Path) -> None:
        """
        Saves the generated graph to a binary file.

        Args:
            path (str | Path): Destination file path.

        Raises:
            RuntimeError: If the graph has not been generated yet.
        """
        if self.indexes is None or self.distances is None:
            raise RuntimeError("Run search before saving results")

        write_graph(path, self.indexes, self.distances)
