import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.neighbors import NearestNeighbors

from fvhd import FVHD
from fvhd.config import FVHDConfig
from knn import NeighborConfig, NeighborGenerator, drop_self, keep_mutual, mutual_mask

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


def random_graph(n, k, seed=0):
    rng = np.random.default_rng(seed)
    others = [rng.permutation(np.delete(np.arange(n), point))[:k] for point in range(n)]
    return np.array(others)


@pytest.mark.parametrize(("n", "k"), [(8, 3), (30, 5), (60, 1), (60, 20)])
def test_mutual_mask_matches_brute_force(n, k):
    indexes = random_graph(n, k)
    neighbor_sets = [set(row) for row in indexes.tolist()]
    expected = [[point in neighbor_sets[j] for j in row] for point, row in enumerate(indexes)]

    np.testing.assert_array_equal(mutual_mask(indexes), expected)


def test_keep_mutual_replaces_one_sided_neighbors_with_self():
    indexes = np.array([[1, 2], [0, 2], [3, 0], [0, 1]])

    np.testing.assert_array_equal(keep_mutual(indexes), [[1, 2], [0, 1], [2, 0], [3, 3]])


def test_mutual_mask_handles_graphs_too_large_for_a_dense_matrix():
    n = 200_000
    ring = (np.arange(n)[:, None] + [1, -1, 2]) % n

    np.testing.assert_array_equal(mutual_mask(ring), np.tile([True, True, False], (n, 1)))


def test_generated_mutual_graph_has_matching_distances(X):
    _, mutual = NeighborGenerator(pd.DataFrame(X), NeighborConfig()).run(nn=5)
    assert mutual.indexes is not None and mutual.distances is not None
    actual = np.linalg.norm(X[:, None] - X[mutual.indexes], axis=2)

    np.testing.assert_allclose(mutual.distances, actual, atol=1e-5)


def test_fit_and_generator_build_the_same_mutual_graph(X):
    _, mutual = NeighborGenerator(pd.DataFrame(X), NeighborConfig()).run(nn=5)
    _, mutual_idx = FVHD(nn=5, mutual_helper_factor=1, verbose=False)._compute_graphs(X)

    np.testing.assert_array_equal(mutual_idx, mutual.indexes)


@pytest.mark.parametrize(
    "options", [{"mutual_neighbors_epochs": None}, {"optimizer": torch.optim.Adam}]
)
def test_mutual_graph_is_not_built_without_a_late_phase(X, options):
    _, mutual_idx = FVHD(nn=5, verbose=False, **options)._compute_graphs(X)

    assert mutual_idx is None


def test_precomputed_mutual_neighbors_are_used(X):
    precomputed = np.zeros((N, 5), dtype=np.int64)
    _, mutual_idx = FVHD(nn=5, verbose=False)._compute_graphs(X, mutual_idx=precomputed)

    assert mutual_idx is precomputed


@pytest.mark.parametrize(("k", "helper_k"), [(3, 3), (3, 12), (5, 20)])
def test_mutual_mask_accepts_neighbors_found_in_a_wider_helper(k, helper_k):
    helper = random_graph(30, helper_k)
    indexes = helper[:, :k]
    helper_sets = [set(row) for row in helper.tolist()]
    expected = [[point in helper_sets[j] for j in row] for point, row in enumerate(indexes)]

    np.testing.assert_array_equal(mutual_mask(indexes, helper), expected)


def test_fit_filters_with_a_helper_graph_wider_than_nn(X):
    nn_idx, mutual_idx = FVHD(nn=5, mutual_helper_factor=4, verbose=False)._compute_graphs(X)
    expected = keep_mutual(nn_idx, expected_neighbors(X, 20))

    assert mutual_idx is not None
    assert nn_idx.shape == mutual_idx.shape == (N, 5)
    np.testing.assert_array_equal(mutual_idx, expected)
    assert (mutual_idx != keep_mutual(nn_idx)).any()


def test_wide_precomputed_graph_serves_as_helper(X):
    model = FVHD(nn=5, mutual_helper_factor=4, verbose=False)
    from_data = model._compute_graphs(X)
    from_graph = model._compute_graphs(X, expected_neighbors(X, 20))

    for expected, actual in zip(from_data, from_graph, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_narrow_precomputed_graph_is_its_own_helper(X):
    nn_idx = expected_neighbors(X, 5)
    _, mutual_idx = FVHD(nn=5, mutual_helper_factor=4, verbose=False)._compute_graphs(X, nn_idx)

    np.testing.assert_array_equal(mutual_idx, keep_mutual(nn_idx))


def test_helper_is_capped_by_the_number_of_points(X):
    few = X[:8]
    nn_idx, mutual_idx = FVHD(nn=5, mutual_helper_factor=4, verbose=False)._compute_graphs(few)

    assert mutual_idx is not None
    assert nn_idx.shape == mutual_idx.shape == (8, 5)


def test_helper_neighbors_are_not_searched_without_a_late_phase(monkeypatch, X):
    searched = []
    search = FVHD._nearest_neighbors

    def traced(self, X, k):
        searched.append(k)
        return search(self, X, k)

    monkeypatch.setattr(FVHD, "_nearest_neighbors", traced)
    FVHD(nn=5, mutual_neighbors_epochs=None, verbose=False)._compute_graphs(X)
    FVHD(nn=5, mutual_neighbors_epochs=10, verbose=False)._compute_graphs(X)

    assert searched == [5, 20]


def test_late_phase_defaults_agree_between_estimator_and_config():
    assert FVHD().mutual_neighbors_epochs == FVHDConfig().mutual_neighbors_epochs
    assert FVHD().mutual_helper_factor == FVHDConfig().mutual_helper_factor
