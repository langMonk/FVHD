import numpy as np
import pytest
import torch
from sklearn.datasets import make_blobs

from fvhd import FVHD

N = 200


def model_with_velocities(velocities, eta=0.2, epoch=0, late_epochs=None):
    model = FVHD(
        epochs=100, verbose=False, mutual_neighbors_epochs=late_epochs, schedule="autoadapt"
    )
    model._step_size = eta
    model._delta_x = velocities
    model._curr_max_velo = torch.full((model._buffer_len,), float(velocities.norm(dim=-1).max()))
    model._current_epoch = epoch
    return model


def adapt(model, steps=1):
    for _ in range(steps):
        model._auto_adaptation(model._delta_x.norm(dim=-1))
    return model._step_size


def balanced_velocities():
    velocities = torch.full((N, 1, 2), 0.1)
    velocities[::2] *= -1
    return velocities


def velocities_with_one_fast_point():
    velocities = torch.full((N, 1, 2), 0.001)
    velocities[0] = 1.0
    return velocities


def test_eta_rises_when_all_points_move_at_similar_speed():
    assert adapt(model_with_velocities(balanced_velocities())) > 0.2


def test_eta_falls_when_one_point_is_much_faster_than_the_rest():
    assert adapt(model_with_velocities(velocities_with_one_fast_point())) < 0.2


def test_eta_stays_within_bounds():
    rising = model_with_velocities(balanced_velocities())
    falling = model_with_velocities(velocities_with_one_fast_point())

    assert adapt(rising, steps=1000) == pytest.approx(0.5)
    assert adapt(falling, steps=1000) == pytest.approx(0.01)


def test_eta_always_falls_in_the_late_phase():
    late = model_with_velocities(balanced_velocities(), epoch=90, late_epochs=20)
    early = model_with_velocities(balanced_velocities(), epoch=10, late_epochs=20)

    assert adapt(late) < 0.2
    assert adapt(early) > 0.2


def test_eta_rises_and_falls_during_a_fit(monkeypatch):
    trace = []
    adaptation = FVHD._auto_adaptation

    def traced(self, sqrt_velocity):
        adaptation(self, sqrt_velocity)
        trace.append(self._step_size)

    monkeypatch.setattr(FVHD, "_auto_adaptation", traced)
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
