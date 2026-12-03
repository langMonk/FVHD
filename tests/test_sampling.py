from typing import Any

import numpy as np
import pytest
import torch

from fvhd import FVHD, engine
from fvhd import fvhd as estimator
from fvhd.sampling import device_generator, random_partners


@pytest.fixture
def X():
    return np.random.default_rng(0).normal(size=(50, 4)).astype(np.float32)


def partners_per_epoch(monkeypatch, X, epochs=6, fit_params=None, **options: Any):
    used = []
    step, distances = engine.force_step, estimator.pair_distances

    def traced_step(*args, **options):
        pool, rows = args[5], args[7]
        used.append(pool.index_select(0, rows).numpy().copy())
        return step(*args, **options)

    def traced_distances(x, index):
        used.append(index.numpy().copy())
        return distances(x, index)

    monkeypatch.setattr(engine, "force_step", traced_step)
    monkeypatch.setattr(estimator, "pair_distances", traced_distances)
    model = FVHD(nn=4, rn=3, epochs=epochs, verbose=False, random_state=0, **options)
    model.fit_transform(X, **(fit_params or {}))
    return used[1::2] if "optimizer" in options else used


def changes(partners):
    return [not np.array_equal(a, b) for a, b in zip(partners, partners[1:], strict=False)]


@pytest.mark.parametrize("n_points", [2, 3, 100])
def test_partners_are_never_the_point_itself(n_points):
    partners = random_partners(n_points, 50)

    assert partners.shape == (50, n_points)
    assert 0 <= partners.min() and partners.max() < n_points
    assert (partners != torch.arange(n_points)).all()


def test_partners_cover_every_other_point_evenly():
    counts = torch.bincount(random_partners(5, 100_000)[:, 0], minlength=5)

    assert counts[0] == 0
    np.testing.assert_allclose(counts[1:], 25_000, rtol=0.05)


def test_device_generator_follows_its_source():
    draws = [
        random_partners(50, 4, generator=device_generator(torch.Generator().manual_seed(s), "cpu"))
        for s in (1, 1, 2)
    ]

    assert torch.equal(draws[0], draws[1])
    assert not torch.equal(draws[0], draws[2])
    assert device_generator(None, "cpu") is None


@pytest.mark.parametrize(
    ("every", "expected"),
    [(1, [True] * 5), (2, [False, True, False, True, False]), (0, [False] * 5)],
)
def test_partners_change_on_schedule(monkeypatch, X, every, expected):
    used = partners_per_epoch(monkeypatch, X, rn_resample_every=every)

    assert changes(used) == expected


def test_given_partners_stay_fixed(monkeypatch, X):
    rn_idx = random_partners(50, 3).T.numpy()
    used = partners_per_epoch(monkeypatch, X, fit_params={"rn_idx": rn_idx})

    assert not any(changes(used))
    np.testing.assert_array_equal(used[0], rn_idx.T)


def test_optimizer_keeps_the_partners_fixed(monkeypatch, X):
    used = partners_per_epoch(monkeypatch, X, optimizer=torch.optim.Adam)

    assert not any(changes(used))


def test_negative_interval_is_rejected(X):
    with pytest.raises(ValueError, match="rn_resample_every"):
        FVHD(rn_resample_every=-1).fit(X)
