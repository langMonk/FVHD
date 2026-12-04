import numpy as np
import pandas as pd
import pytest
from sklearn.neighbors import NearestNeighbors

from fvhd import FVHD
from fvhd.knn import NeighborConfig, NeighborGenerator, nearest_neighbors, resolve_backend, search

X = np.random.default_rng(0).normal(size=(3000, 8)).astype(np.float32)
needs_nndescent = pytest.mark.skipif(
    not search.nndescent_installed(), reason="needs pynndescent (fvhd[fast])"
)


def exact(points, k, metric="euclidean"):
    return NearestNeighbors(n_neighbors=k, metric=metric).fit(points).kneighbors()[1]


def recall(found, truth):
    return np.mean([np.isin(row, expected).mean() for row, expected in zip(found, truth)])


def test_exact_search_matches_scikit_learn_without_the_point_itself():
    indexes, distances = nearest_neighbors(X, 10, backend="exact")

    np.testing.assert_array_equal(indexes, exact(X, 10))
    assert not (indexes == np.arange(len(X))[:, None]).any()
    assert (np.diff(distances, axis=1) >= 0).all()


@needs_nndescent
@pytest.mark.parametrize("metric", ["euclidean", "cosine", "cityblock"])
def test_nndescent_finds_almost_every_neighbour(metric):
    indexes, distances = nearest_neighbors(X, 10, metric, "nndescent", random_state=0)

    assert recall(indexes, exact(X, 10, metric)) > 0.99
    assert not (indexes == np.arange(len(X))[:, None]).any()
    assert indexes.shape == distances.shape == (len(X), 10)


@needs_nndescent
def test_nndescent_repeats_with_a_seed():
    first = nearest_neighbors(X, 10, backend="nndescent", random_state=0)[0]
    second = nearest_neighbors(X, 10, backend="nndescent", random_state=0)[0]

    np.testing.assert_array_equal(first, second)


@needs_nndescent
def test_rows_that_nndescent_leaves_short_are_searched_exactly(monkeypatch):
    import pynndescent

    class Short:
        def __init__(self, data, n_neighbors, **options):
            truth = NearestNeighbors(n_neighbors=n_neighbors).fit(data).kneighbors(data)
            self.neighbor_graph = truth[1].copy(), truth[0].copy()
            self.neighbor_graph[0][:5, -3:] = -1

    monkeypatch.setattr(pynndescent, "NNDescent", Short)
    indexes, _ = nearest_neighbors(X, 10, backend="nndescent")

    np.testing.assert_array_equal(indexes[:5], exact(X, 10)[:5])


def test_auto_searches_small_data_exactly():
    assert resolve_backend("auto", search.APPROXIMATE_AFTER, "euclidean") == "exact"


@needs_nndescent
def test_auto_switches_to_nndescent_for_large_data():
    assert resolve_backend("auto", search.APPROXIMATE_AFTER + 1, "euclidean") == "nndescent"
    assert resolve_backend("auto", search.APPROXIMATE_AFTER + 1, "precomputed") == "exact"


def test_auto_warns_when_large_data_has_no_approximate_search(monkeypatch):
    monkeypatch.setattr(search, "nndescent_installed", lambda: False)

    with pytest.warns(UserWarning, match="fvhd\\[fast\\]"):
        assert resolve_backend("auto", search.APPROXIMATE_AFTER + 1, "euclidean") == "exact"
    with pytest.raises(ImportError, match="fvhd\\[fast\\]"):
        resolve_backend("nndescent", 10, "euclidean")


@needs_nndescent
def test_nndescent_rejects_a_metric_it_does_not_know():
    with pytest.raises(ValueError, match="does not support"):
        resolve_backend("nndescent", 10, "precomputed")


@needs_nndescent
def test_fit_uses_the_chosen_backend(monkeypatch):
    calls = []
    original = search.nearest_neighbors

    def traced(points, k, metric, backend, *args):
        calls.append(backend)
        return original(points, k, metric, backend, *args)

    monkeypatch.setattr("fvhd.fvhd.nearest_neighbors", traced)
    FVHD(knn_backend="nndescent", epochs=5, verbose=False, random_state=0).fit(X)

    assert calls == ["nndescent"]


def test_memory_caches_the_search(tmp_path, monkeypatch):
    calls = []
    original = search.nearest_neighbors

    def counted(points, k, metric="euclidean", backend="auto", n_jobs=-1, random_state=None):
        calls.append(1)
        return original(points, k, metric, backend, n_jobs, random_state)

    monkeypatch.setattr("fvhd.fvhd.nearest_neighbors", counted)
    model = FVHD(memory=str(tmp_path), epochs=5, verbose=False, random_state=0)
    first = model.fit_transform(X[:500])
    second = model.fit_transform(X[:500])

    assert len(calls) == 1
    np.testing.assert_array_equal(first, second)


def test_the_generator_uses_the_backend():
    generator = NeighborGenerator(pd.DataFrame(X[:500]), NeighborConfig(backend="exact"))
    knn, _ = generator.run(nn=5)

    np.testing.assert_array_equal(knn.indexes, exact(X[:500], 5))
