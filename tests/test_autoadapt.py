import numpy as np
import pytest
import torch
from sklearn.datasets import make_blobs

from fvhd import FVHD, engine
from fvhd.engine import MAX_ETA, MIN_ETA, SPEED_HISTORY, adapt

N = 200


def adapted(velocities, eta=0.2, late=False, steps=1):
    eta_t = torch.tensor(eta)
    speed = velocities.norm(dim=-1, keepdim=True)
    speeds = torch.full((SPEED_HISTORY,), float(speed.max()))
    for _ in range(steps):
        mean_square = velocities.square().sum(-1).mean()
        eta_t, speeds = adapt(eta_t, speeds, speed.max(), mean_square, late)
    return float(eta_t)


def balanced_velocities():
    velocities = torch.full((N, 2), 0.1)
    velocities[::2] *= -1
    return velocities


def velocities_with_one_fast_point():
    velocities = torch.full((N, 2), 0.001)
    velocities[0] = 1.0
    return velocities


def test_eta_rises_when_all_points_move_at_similar_speed():
    assert adapted(balanced_velocities()) > 0.2


def test_eta_falls_when_one_point_is_much_faster_than_the_rest():
    assert adapted(velocities_with_one_fast_point()) < 0.2


def test_eta_stays_within_bounds():
    assert adapted(balanced_velocities(), steps=1000) == pytest.approx(MAX_ETA)
    assert adapted(velocities_with_one_fast_point(), steps=1000) == pytest.approx(MIN_ETA)


def test_eta_always_falls_in_the_late_phase():
    assert adapted(balanced_velocities(), late=True) < 0.2
    assert adapted(balanced_velocities(), late=False) > 0.2


def test_eta_rises_and_falls_during_a_fit(monkeypatch):
    trace = []
    step = engine.force_step

    def traced(*args, **options):
        result = step(*args, **options)
        trace.append(float(result[2]))
        return result

    monkeypatch.setattr(engine, "force_step", traced)
    torch.manual_seed(0)
    X, _ = make_blobs(2000, n_features=20, centers=5, random_state=0)
    FVHD(
        nn=5,
        epochs=600,
        verbose=False,
        mutual_neighbors_epochs=None,
        schedule="autoadapt",
        rn_targets="unit",
    ).fit_transform(X)

    changes = np.sign(np.diff(trace))
    assert (changes > 0).any() and (changes < 0).any()
