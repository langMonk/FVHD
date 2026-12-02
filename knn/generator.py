from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.neighbors import NearestNeighbors

from .base import GraphData
from .graph import Graph
from .neighbors import keep_mutual


@dataclass
class NeighborConfig:
    """Configuration for neighbor generation."""

    metric: str = "euclidean"
    n_jobs: int = -1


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
        nbrs = NearestNeighbors(
            n_neighbors=nn, metric=self.config.metric, n_jobs=self.config.n_jobs
        ).fit(self.X)
        self.distances, self.indexes = nbrs.kneighbors()

        mutual_indexes = keep_mutual(self.indexes)
        mutual_distances = np.where(mutual_indexes == self.indexes, self.distances, 0)
        return Graph(GraphData(indexes=self.indexes, distances=self.distances)), Graph(
            GraphData(indexes=mutual_indexes, distances=mutual_distances)
        )

    def save_binary(self, path: Path) -> None:
        """
        Saves the generated graph to a binary file.

        Args:
            path (Path): Destination file path.

        Raises:
            RuntimeError: If the graph has not been generated yet.
        """
        if self.indexes is None or self.distances is None:
            raise RuntimeError("Run search before saving results")

        with open(path, "wb") as f:
            header = f"{self.N};{self.nn};8\n".encode("ascii")
            f.write(header)
            f.write((0x01020304).to_bytes(8, byteorder="little"))

            mask = np.arange(len(self.indexes))[:, None] != self.indexes
            valid_idx_rows, valid_idx_cols = np.where(mask)

            valid_indexes = self.indexes[valid_idx_rows, valid_idx_cols]
            valid_distances = self.distances[valid_idx_rows, valid_idx_cols]

            dt = np.dtype([("idx", "<i8"), ("dist", "<f4")])
            combined: Any = np.empty(len(valid_indexes), dtype=dt)
            combined["idx"] = valid_indexes
            combined["dist"] = valid_distances.astype(np.float32)

            f.write(combined.tobytes())
