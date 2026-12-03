import numpy as np
import pytest
import torch
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from fvhd import FVHD
from fvhd.config import FVHDConfig
from fvhd.sampling import PartnerPool, original_distances, scaled_targets

X = np.random.default_rng(0).normal(size=(200, 5)).astype(np.float32)
SCIPY_NAMES = {"l2": "euclidean", "manhattan": "cityblock", "l1": "cityblock"}


def grid(side=30):
    axis = np.arange(side, dtype=np.float32)
    return np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)


@pytest.mark.parametrize(
    "metric",
    ["euclidean", "l2", "sqeuclidean", "manhattan", "l1", "cityblock", "chebyshev", "cosine"],
)
def test_original_distances_follow_the_metric(metric):
    partners = torch.randint(len(X), (len(X), 3), generator=torch.Generator().manual_seed(0))
    expected = cdist(X, X, SCIPY_NAMES.get(metric, metric))
    rows = np.arange(len(X))[:, None]

    distances = original_distances(torch.tensor(X), partners, metric)

    np.testing.assert_allclose(distances, expected[rows, partners.numpy()], rtol=1e-4, atol=1e-5)


def test_precomputed_distances_are_read_from_the_matrix():
    matrix = torch.tensor(cdist(X, X), dtype=torch.float32)
    partners = torch.randint(len(X), (len(X), 2), generator=torch.Generator().manual_seed(0))

    distances = original_distances(matrix, partners, "precomputed")

    torch.testing.assert_close(distances, matrix.gather(1, partners))


def test_targets_have_a_mean_of_one():
    targets = scaled_targets(torch.tensor([1.0, 2.0, 3.0, 6.0]))

    torch.testing.assert_close(targets, torch.tensor([1 / 3, 2 / 3, 1.0, 2.0]))
    torch.testing.assert_close(scaled_targets(torch.zeros(4)), torch.ones(4))


def test_pool_draws_distinct_columns_with_their_targets():
    pool = PartnerPool(torch.tensor(X), "euclidean", 8, generator=torch.Generator().manual_seed(0))
    expected = scaled_targets(original_distances(torch.tensor(X), pool.partners, "euclidean"))

    for _ in range(300):
        partners, targets = pool.draw(3)
        columns = [(pool.partners == partners[:, [k]]).all(dim=0).nonzero() for k in range(3)]
        assert all(len(found) >= 1 for found in columns)
        torch.testing.assert_close(targets, expected[:, [int(c[0]) for c in columns]])
        assert len({int(c[0]) for c in columns}) == 3 or pool.partners.unique().numel() < 8
    assert (pool.partners != torch.arange(len(X))[:, None]).all()


def test_given_partners_get_their_scaled_distances():
    rn_idx = np.random.default_rng(1).integers(0, len(X), (len(X), 2))
    model = FVHD(epochs=3, verbose=False, random_state=0)
    model.fit(X, rn_idx=rn_idx)

    rows = np.arange(len(X))[:, None]
    distances = np.linalg.norm(X[rows] - X[rn_idx], axis=-1)
    np.testing.assert_allclose(
        np.asarray(model._rn_targets)[..., 0], distances / distances.mean(), rtol=1e-5
    )


@pytest.mark.parametrize("options", [{"rn_targets": "unit"}, {"kernel": "cauchy"}])
def test_unit_targets_and_the_cauchy_kernel_need_no_distances(options):
    model = FVHD(epochs=3, verbose=False, random_state=0, **options)
    model.fit(X)

    assert model._rn_targets == 1.0 and model._pool is None


def test_graded_targets_keep_more_global_structure():
    points = grid()
    sample = np.random.default_rng(0).choice(len(points), 300, replace=False)

    def correlation(**options):
        embedding = FVHD(epochs=400, verbose=False, random_state=0, **options).fit_transform(points)
        original = cdist(points[sample], points[sample])[np.triu_indices(len(sample), 1)]
        embedded = cdist(embedding[sample], embedding[sample])[np.triu_indices(len(sample), 1)]
        return spearmanr(original, embedded)[0]

    assert correlation() > correlation(rn_targets="unit") + 0.005


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({}, 2.0),
        ({"rn_targets": "unit"}, 0.1),
        ({"kernel": "cauchy"}, 30.0),
        ({"kernel": "cauchy", "c": 5.0}, 5.0),
        ({"c": 0.5}, 0.5),
        ({"optimizer": torch.optim.Adam}, 0.1),
        ({"optimizer": torch.optim.Adam, "kernel": "cauchy"}, 30.0),
    ],
)
def test_c_defaults_to_the_value_for_the_kernel_and_targets(options, expected):
    assert FVHDConfig(**options).resolved_c == expected


def test_graded_targets_reject_an_unknown_metric():
    with pytest.raises(ValueError, match="rn_targets='unit'"):
        FVHD(metric="hamming", verbose=False).fit(X)
    FVHDConfig(metric="hamming", rn_targets="unit")
    FVHDConfig(metric="hamming", kernel="cauchy")
