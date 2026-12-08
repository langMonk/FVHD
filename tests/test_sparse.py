from typing import Any

import numpy as np
import pytest
import scipy.sparse as sp
import torch
from sklearn.neighbors import NearestNeighbors

import fvhd.fvhd
from fvhd import FVHD
from fvhd.knn import nearest_neighbors, resolve_backend, search
from fvhd.sampling import original_distances

needs_nndescent = pytest.mark.skipif(
    not search.nndescent_installed(), reason="needs pynndescent (fvhd[fast])"
)
SPARSE = sp.random(600, 400, density=0.03, format="csr", random_state=0, dtype=np.float32)


def embed(X, **options: Any):
    return FVHD(verbose=False, **options).fit_transform(X)


def binary(n=600, features=300, density=0.05):
    rng = np.random.default_rng(0)
    return sp.csr_matrix((rng.random((n, features)) < density).astype(np.float32))


@pytest.mark.parametrize("metric", ["euclidean", "cosine", "manhattan"])
@pytest.mark.parametrize("reorder_after", [100_000, 100])
def test_sparse_data_embed_like_the_same_data_dense(monkeypatch, metric, reorder_after):
    monkeypatch.setattr(fvhd.fvhd, "REORDER_AFTER", reorder_after)
    options: dict[str, Any] = dict(
        metric=metric, init="random", rn_targets="unit", epochs=100, random_state=0
    )

    from_sparse = embed(SPARSE, **options)
    from_dense = embed(SPARSE.toarray(), **options)

    np.testing.assert_array_equal(from_sparse, from_dense)


@pytest.mark.parametrize(
    "metric",
    ["euclidean", "l2", "sqeuclidean", "manhattan", "l1", "cityblock", "chebyshev", "cosine"],
)
def test_sparse_targets_match_dense_targets(metric):
    n_points = SPARSE.shape[0]
    partners = torch.randint(n_points, (n_points, 3), generator=torch.Generator().manual_seed(0))
    rows = sp.csr_matrix(SPARSE.multiply((np.arange(n_points) != 5)[:, None]))

    sparse = original_distances(rows, partners, metric)
    dense = original_distances(torch.tensor(rows.toarray()), partners, metric)

    np.testing.assert_allclose(sparse, dense, rtol=1e-5, atol=1e-6)


def test_precomputed_sparse_distances_have_no_targets():
    graph = (np.arange(20)[:, None] + np.arange(1, 9)) % 20
    model = FVHD(metric="precomputed", init="random", verbose=False)

    with pytest.raises(ValueError, match="dense matrix"):
        model.fit_transform(sp.csr_matrix(np.ones((20, 20))), nn_idx=graph)


def test_sparse_data_start_at_their_principal_components():
    rng = np.random.default_rng(0)
    low_rank = rng.normal(size=(300, 2)) * [4, 2] @ rng.normal(size=(2, 50))
    X = sp.csr_matrix(np.where(rng.random((300, 50)) < 0.3, low_rank, 0))
    from_sparse = embed(X, epochs=0)
    from_dense = embed(X.toarray(), epochs=0)

    np.testing.assert_allclose(np.abs(from_sparse), np.abs(from_dense), atol=1e-3)


@needs_nndescent
def test_auto_uses_nndescent_for_large_sparse_data_and_metrics_exact_search_lacks():
    assert resolve_backend("auto", 100, "jaccard", sparse=True) == "nndescent"
    assert resolve_backend("auto", 100, "cosine", sparse=True) == "exact"
    assert resolve_backend("auto", 100, "jaccard", sparse=False) == "exact"
    assert (
        resolve_backend("auto", search.APPROXIMATE_SPARSE_AFTER, "cosine", sparse=True) == "exact"
    )
    assert (
        resolve_backend("auto", search.APPROXIMATE_SPARSE_AFTER + 1, "cosine", True) == "nndescent"
    )
    with pytest.raises(ValueError, match="sparse data"):
        resolve_backend("nndescent", 100, "dot", sparse=True)


@needs_nndescent
def test_jaccard_neighbours_of_sparse_binary_data():
    X = binary()
    truth = NearestNeighbors(n_neighbors=10, metric="jaccard").fit(X.toarray().astype(bool))
    distances = truth.kneighbors()[0]

    indexes, found = nearest_neighbors(X, 10, "jaccard", random_state=0)

    assert not (indexes == np.arange(X.shape[0])[:, None]).any()
    assert np.isclose(found, distances, atol=1e-6).mean() > 0.99


@needs_nndescent
def test_rows_that_nndescent_leaves_short_on_sparse_data_are_queried_again(monkeypatch):
    import pynndescent

    n_points = binary().shape[0]

    class Short:
        def __init__(self, data, n_neighbors, **options):
            indexes = (np.arange(n_points)[:, None] + np.arange(n_neighbors)) % n_points
            indexes[:5, 5:] = -1
            self.neighbor_graph = indexes, np.zeros(indexes.shape, dtype=np.float32)

        def query(self, rows, k):
            first = np.arange(5)[:, None]
            return (first + 100 + np.arange(k)) % n_points, np.ones((5, k), dtype=np.float32)

    monkeypatch.setattr(pynndescent, "NNDescent", Short)
    indexes, _ = nearest_neighbors(binary(), 10, "jaccard", "nndescent")

    np.testing.assert_array_equal(indexes[:5], np.arange(5)[:, None] + 100 + np.arange(10))
