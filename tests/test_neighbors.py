import numpy as np
import pandas as pd
import pytest
from sklearn.neighbors import NearestNeighbors

from fvhd import FVHD
from knn import NeighborConfig, NeighborGenerator, drop_self

N = 60


@pytest.fixture
def X():
    return np.random.default_rng(0).normal(size=(N, 4)).astype(np.float32)


@pytest.fixture
def X_with_duplicates(X):
    X[:20] = X[0]
    return X


def expected_neighbors(X, k):
    return NearestNeighbors(n_neighbors=k).fit(X).kneighbors(return_distance=False)


def neighbors_used_by_fit(monkeypatch, X, nn, **fit_params):
    used = {}

    def capture(self, x_data, nn_flat, rn_flat, mutual_idx):
        used["nn"] = nn_flat.numpy().reshape(len(X), nn)
        return np.zeros((len(X), 2))

    monkeypatch.setattr(FVHD, "_force_directed_method", capture)
    FVHD(nn=nn, verbose=False).fit_transform(X, **fit_params)
    return used["nn"]


def contains_self(indexes):
    return (indexes == np.arange(len(indexes))[:, None]).any()


@pytest.mark.parametrize("nn", [1, 2, 5])
def test_fit_uses_exactly_nn_real_neighbors(monkeypatch, X, nn):
    np.testing.assert_array_equal(
        neighbors_used_by_fit(monkeypatch, X, nn), expected_neighbors(X, nn)
    )


def test_fit_never_uses_self_with_duplicated_rows(monkeypatch, X_with_duplicates):
    assert not contains_self(neighbors_used_by_fit(monkeypatch, X_with_duplicates, 5))


def test_generated_graph_excludes_self_and_is_used_as_is(monkeypatch, X):
    graph, _ = NeighborGenerator(pd.DataFrame(X), NeighborConfig()).run(nn=5)

    np.testing.assert_array_equal(graph.indexes, expected_neighbors(X, 5))
    assert graph.distances is not None and (graph.distances > 0).all()
    np.testing.assert_array_equal(
        neighbors_used_by_fit(monkeypatch, X, 5, graph=graph), graph.indexes
    )


def test_generated_graph_excludes_self_with_duplicated_rows(X_with_duplicates):
    graph, _ = NeighborGenerator(pd.DataFrame(X_with_duplicates), NeighborConfig()).run(nn=5)

    assert not contains_self(graph.indexes)


def test_self_is_dropped_from_precomputed_neighbors(monkeypatch, X):
    with_self = NearestNeighbors(n_neighbors=6).fit(X).kneighbors(X, return_distance=False)

    np.testing.assert_array_equal(
        neighbors_used_by_fit(monkeypatch, X, 5, nn_idx=with_self), expected_neighbors(X, 5)
    )


def test_precomputed_neighbors_without_enough_columns_are_rejected(X):
    with_self = NearestNeighbors(n_neighbors=5).fit(X).kneighbors(X, return_distance=False)

    with pytest.raises(ValueError, match="5 neighbors"):
        FVHD(nn=5, verbose=False).fit_transform(X, nn_idx=with_self)


def test_drop_self_wherever_it_appears():
    self_first = [0, 1, 2]
    self_second = [0, 1, 2]
    self_missing = [0, 1, 3]
    indexes = np.array([self_first, self_second, self_missing])

    np.testing.assert_array_equal(drop_self(indexes, 2), [[1, 2], [0, 2], [0, 1]])


def test_mutual_neighbors_are_real_and_complete(X):
    nn_idx, _, mutual_idx, _ = FVHD(nn=5, verbose=False)._compute_graphs(X)
    neighbor_sets = [set(row) for row in nn_idx]

    for point, row in enumerate(mutual_idx):
        mutual = {j for j in neighbor_sets[point] if point in neighbor_sets[j]}
        assert set(row) == (mutual or {point})
        assert point not in neighbor_sets[point]
