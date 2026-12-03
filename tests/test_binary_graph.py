import struct

import numpy as np
import pandas as pd
import pytest

from fvhd import FVHD
from fvhd.knn import Graph, NeighborConfig, NeighborGenerator

NN = 6
VISKIT_FILE = (
    b"2;2;8\n"
    + struct.pack("<q", 0x01020304)
    + struct.pack("<qfqf", 1, 0.5, 7, 1.5)
    + struct.pack("<qfqf", 0, 0.25, 9, 2.5)
)


@pytest.fixture(params=[0, 20], ids=["distinct", "duplicates"])
def X(request):
    X = np.random.default_rng(0).normal(size=(60, 4)).astype(np.float32)
    X[: request.param] = X[0]
    return X


@pytest.fixture
def generator(X):
    generator = NeighborGenerator(pd.DataFrame(X), NeighborConfig())
    generator.run(nn=NN)
    return generator


@pytest.fixture
def path(tmp_path):
    return tmp_path / "graph.bin"


def load(path, nn):
    graph = Graph()
    graph.load_binary(path, nn)
    return graph


@pytest.mark.parametrize("nn", [1, 4, NN])
def test_round_trip_keeps_the_nearest_columns(generator, path, nn):
    generator.save_binary(path)
    graph = load(path, nn)

    np.testing.assert_array_equal(graph.indexes, generator.indexes[:, :nn])
    np.testing.assert_array_equal(graph.distances, generator.distances[:, :nn].astype(np.float32))
    assert graph.indexes.dtype == np.int64 and graph.distances.dtype == np.float32


def test_loaded_graph_gives_the_same_embedding(X, generator, path):
    generator.save_binary(path)
    model = FVHD(
        nn=2, epochs=20, mutual_neighbors_epochs=5, device="cpu", random_state=0, verbose=False
    )

    from_memory = model.fit_transform(X, nn_idx=generator.indexes)
    from_file = model.fit_transform(X, graph=load(path, NN))

    np.testing.assert_array_equal(from_memory, from_file)


def test_layout_matches_viskit(path):
    path.write_bytes(VISKIT_FILE)
    graph = load(path, 2)

    np.testing.assert_array_equal(graph.indexes, [[1, 7], [0, 9]])
    np.testing.assert_array_equal(graph.distances, [[0.5, 1.5], [0.25, 2.5]])

    generator = NeighborGenerator(pd.DataFrame(np.zeros((2, 1))), NeighborConfig())
    generator.indexes, generator.distances = graph.indexes, graph.distances
    generator.save_binary(path)
    assert path.read_bytes() == VISKIT_FILE


@pytest.mark.parametrize(
    ("content", "nn", "message"),
    [
        (b"", 1, "not a graph file"),
        (VISKIT_FILE.replace(b"\x04\x03\x02\x01", b"\x01\x02\x03\x04"), 1, "not a graph file"),
        (VISKIT_FILE[:-1], 1, "should have 62 bytes, but has 61"),
        (VISKIT_FILE + b"\0" * 12, 1, "should have 62 bytes, but has 74"),
        (VISKIT_FILE, 3, "stores 2 neighbors per point, cannot load 3"),
        (VISKIT_FILE, 0, "cannot load 0"),
    ],
    ids=["empty", "wrong magic", "truncated", "uneven rows", "too many", "none"],
)
def test_unusable_files_are_rejected(path, content, nn, message):
    path.write_bytes(content)
    with pytest.raises(ValueError, match=message):
        load(path, nn)


def test_saving_before_the_search_is_an_error(path):
    generator = NeighborGenerator(pd.DataFrame(np.zeros((2, 1))), NeighborConfig())
    with pytest.raises(RuntimeError, match="Run search"):
        generator.save_binary(path)
