import numpy as np
import pytest

from fvhd import FVHD

X = np.random.default_rng(0).normal(size=(60, 4)).astype(np.float32)
FAR_APART = np.random.default_rng(1).normal(scale=100, size=(60, 2))
DAMPED_LIMIT = FVHD._max_velocity * FVHD._vel_dump


def speeds_after_first_steps(monkeypatch, init, velocity_limit=True):
    model = FVHD(
        nn=3, epochs=5, init=init, velocity_limit=velocity_limit, verbose=False, random_state=0
    )
    speeds = []
    step = getattr(model, "_FVHD__force_directed_step")

    def traced(*args):
        loss = step(*args)
        assert model._delta_x is not None
        speeds.append(model._delta_x.norm(dim=-1).squeeze().numpy())
        return loss

    monkeypatch.setattr(model, "_FVHD__force_directed_step", traced)
    model.fit(X)
    return np.array(speeds)


def test_fast_points_are_capped_and_damped(monkeypatch):
    speeds = speeds_after_first_steps(monkeypatch, FAR_APART)

    np.testing.assert_allclose(speeds[0], DAMPED_LIMIT, rtol=1e-5)
    assert speeds.max() == pytest.approx(DAMPED_LIMIT, rel=1e-5)


def test_only_points_above_the_limit_are_slowed_beyond_damping(monkeypatch):
    capped = speeds_after_first_steps(monkeypatch, "pca")[0]
    free = speeds_after_first_steps(monkeypatch, "pca", velocity_limit=False)[0]

    assert (free < FVHD._max_velocity).any() and (free > FVHD._max_velocity).any()
    expected = FVHD._vel_dump * np.minimum(free, FVHD._max_velocity)
    np.testing.assert_allclose(capped, expected, rtol=1e-5)
