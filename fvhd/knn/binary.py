import re
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

MAGIC = (0x01020304).to_bytes(8, byteorder="little")
HEADER = re.compile(rb"(\d+);(\d+);8\n" + re.escape(MAGIC))
MAX_HEADER_BYTES = 72
EDGE = np.dtype([("index", "<i8"), ("distance", "<f4")])


def write_graph(path: str | Path, indexes: NDArray, distances: NDArray) -> None:
    n_points, nn = indexes.shape
    edges: Any = np.empty((n_points, nn), dtype=EDGE)
    edges["index"] = indexes
    edges["distance"] = distances
    with open(path, "wb") as file:
        file.write(f"{n_points};{nn};8\n".encode("ascii") + MAGIC)
        edges.tofile(file)


def read_graph(path: str | Path, nn: int) -> tuple[NDArray, NDArray]:
    with open(path, "rb") as file:
        header = HEADER.match(file.read(MAX_HEADER_BYTES))
    if header is None:
        raise ValueError(f"{path} is not a graph file")

    n_points, stored_nn = map(int, header.groups())
    if not 1 <= nn <= stored_nn:
        raise ValueError(f"{path} stores {stored_nn} neighbors per point, cannot load {nn}")

    expected_size = header.end() + n_points * stored_nn * EDGE.itemsize
    actual_size = Path(path).stat().st_size
    if actual_size != expected_size:
        raise ValueError(f"{path} should have {expected_size} bytes, but has {actual_size}")

    shape = (n_points, stored_nn)
    edges: Any = np.memmap(path, dtype=EDGE, mode="r", offset=header.end(), shape=shape)[:, :nn]
    return np.array(edges["index"], dtype=np.int64), np.array(edges["distance"], dtype=np.float32)
