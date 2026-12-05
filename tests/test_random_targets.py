import numpy as np
import pytest
import torch
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

from fvhd import FVHD
from fvhd.config import FVHDConfig
from fvhd.sampling import (
    PartnerSampler,
    ShiftSampler,
    original_distances,
    random_partners,
    scaled_targets,
)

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


def test_an_exponent_spreads_the_targets_before_scaling():
    targets = scaled_targets(torch.tensor([1.0, 2.0, 3.0, 6.0]), 2.0)

    torch.testing.assert_close(targets, torch.tensor([1.0, 4.0, 9.0, 36.0]) / 12.5)


def test_the_exponent_must_be_positive():
    with pytest.raises(ValueError, match="greater than 0"):
        FVHDConfig(rn_target_exponent=0)


def test_pool_draws_distinct_rows_with_their_targets():
    generator = torch.Generator().manual_seed(0)
    partners = random_partners(len(X), 8, generator=generator)
    targets = torch.rand(partners.shape, generator=generator)
    sampler = PartnerSampler(partners, targets, 3, every=1, generator=generator)

    for epoch in range(1, 300):
        sampler.draw(epoch)
        drawn, drawn_targets = sampler.current()
        assert len(set(sampler.rows.tolist())) == 3
        torch.testing.assert_close(drawn, partners[sampler.rows])
        torch.testing.assert_close(drawn_targets, targets[sampler.rows])
    assert (partners != torch.arange(len(X))).all()


@pytest.mark.parametrize("n_points", [5, 1000])
def test_shifts_pair_every_point_once_each_way(n_points):
    sampler = ShiftSampler.random(n_points, 3, 1, torch.device("cpu"), torch.int64)

    for epoch in range(1, 50):
        sampler.draw(epoch)
        partners, _ = sampler.current()
        assert len(set(sampler.shifts.tolist())) == min(3, n_points - 1)
        assert (partners != torch.arange(n_points)).all()
        for row in partners:
            assert sorted(row.tolist()) == list(range(n_points))


def fitted_engine(monkeypatch, model, **fit_params):
    captured = []
    run = FVHD._force_directed_method

    def traced(self, engine):
        captured.append(engine)
        return run(self, engine)

    monkeypatch.setattr(FVHD, "_force_directed_method", traced)
    model.fit(X, **fit_params)
    return captured[0]


@pytest.mark.parametrize("exponent", [1.0, 1.5])
def test_given_partners_get_their_scaled_distances(monkeypatch, exponent):
    rn_idx = np.random.default_rng(1).integers(0, len(X), (len(X), 2))
    model = FVHD(epochs=3, verbose=False, random_state=0, rn_target_exponent=exponent)
    engine = fitted_engine(monkeypatch, model, rn_idx=rn_idx)

    rows = np.arange(len(X))[:, None]
    powered = np.linalg.norm(X[rows] - X[rn_idx], axis=-1) ** exponent
    targets = engine.sampler.current()[1].T.numpy()
    np.testing.assert_allclose(targets, powered / powered.mean(), rtol=1e-5)


@pytest.mark.parametrize("options", [{"rn_targets": "unit"}, {"kernel": "cauchy"}])
def test_unit_targets_and_the_cauchy_kernel_need_no_distances(monkeypatch, options):
    model = FVHD(epochs=3, verbose=False, random_state=0, **options)
    sampler = fitted_engine(monkeypatch, model).sampler
    assert sampler.shifted and sampler.current()[1] is None


def test_graded_targets_keep_more_global_structure():
    points = grid()
    sample = np.random.default_rng(0).choice(len(points), 300, replace=False)

    def correlation(**options):
        embedding = FVHD(epochs=400, verbose=False, random_state=0, **options).fit_transform(points)
        original = cdist(points[sample], points[sample])[np.triu_indices(len(sample), 1)]
        embedded = cdist(embedding[sample], embedding[sample])[np.triu_indices(len(sample), 1)]
        return spearmanr(original, embedded)[0]

    assert correlation(spread=None) > correlation(rn_targets="unit", spread=None) + 0.005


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
