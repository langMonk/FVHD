import numpy as np
import pydantic
import pytest
import torch
from sklearn.neighbors import NearestNeighbors

from benchmarks import methods
from fvhd import FVHD
from fvhd.knn import shared_neighbor_weights


@pytest.fixture
def X():
    return np.random.default_rng(0).normal(size=(80, 4)).astype(np.float32)


def nearest(X, k):
    return NearestNeighbors(n_neighbors=k).fit(X).kneighbors(return_distance=False)


def brute_force(neighbors, nn, k):
    sets = [{i, *row[:k]} for i, row in enumerate(neighbors)]
    jaccard = np.array(
        [
            [len(sets[i] & sets[j]) / len(sets[i] | sets[j]) for j in row[:nn]]
            for i, row in enumerate(neighbors)
        ]
    )
    return jaccard / jaccard.mean()


@pytest.mark.parametrize(
    ("n", "nn", "k"), [(80, 5, 15), (400, 30, 200)], ids=["one chunk", "many chunks"]
)
def test_weights_are_normalised_jaccard_overlaps(n, nn, k):
    neighbors = nearest(np.random.default_rng(1).normal(size=(n, 3)), k)
    weights = shared_neighbor_weights(neighbors, nn, k)

    np.testing.assert_allclose(weights, brute_force(neighbors, nn, k), rtol=1e-5)
    assert weights.mean() == pytest.approx(1)


def test_every_edge_keeps_some_weight():
    ring = np.array([[1, 2], [2, 3], [3, 0], [0, 1]])

    assert (shared_neighbor_weights(ring, 2, 2) > 0).all()


@pytest.mark.parametrize("late", [None, 300])
def test_graph_is_searched_wide_enough_for_the_weights(X, late):
    model = FVHD(nn=5, shared_neighbors=15, mutual_neighbors_epochs=late, verbose=False)
    _, _, weights = model._compute_graphs(X)

    np.testing.assert_array_equal(weights, shared_neighbor_weights(nearest(X, 15), 5, 15))


def test_no_weights_without_the_option(X):
    assert FVHD(nn=5, verbose=False)._compute_graphs(X)[2] is None


def test_precomputed_weights_are_used(X):
    precomputed = np.full((len(X), 5), 0.5)
    model = FVHD(nn=5, shared_neighbors=15, verbose=False)

    assert model._compute_graphs(X, nn_weights=precomputed)[2] is precomputed


@pytest.mark.parametrize("optimizer", [None, torch.optim.Adam])
def test_weights_reach_the_fit(X, optimizer):
    def fit(**fit_params):
        model = FVHD(
            nn=5,
            epochs=30,
            mutual_neighbors_epochs=10,
            optimizer=optimizer,
            verbose=False,
            random_state=0,
        )
        return model.fit_transform(X, **fit_params)

    unweighted = fit()
    uniform = fit(nn_weights=np.ones((len(X), 5)))
    weighted = fit(nn_weights=np.random.default_rng(2).uniform(0, 2, size=(len(X), 5)))

    np.testing.assert_array_equal(uniform, unweighted)
    assert not np.allclose(weighted, unweighted)


@pytest.mark.parametrize("size", [0, 4])
def test_size_must_cover_the_neighbor_edges(X, size):
    with pytest.raises(pydantic.ValidationError, match="at least nn=5|greater than or equal to 1"):
        FVHD(nn=5, shared_neighbors=size, verbose=False).fit(X)


def test_cached_graphs_are_separate_for_each_size(X):
    runner = methods.FVHDRunner()
    for size in (None, 8, 15):
        runner(X, {"epochs": 1, "nn": 3, "shared_neighbors": size}, 0, "cpu")

    assert len(runner._graphs) == 3
