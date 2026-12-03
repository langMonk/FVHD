from typing import Any

import numpy as np
import pytest
import torch
from sklearn.base import clone

from fvhd import FVHD
from fvhd.config import FVHDConfig
from fvhd.schedules import STEP_FACTORS

EPOCHS = 50


@pytest.fixture
def X():
    return np.random.default_rng(0).normal(size=(60, 4)).astype(np.float32)


def step_sizes_used(monkeypatch, X, **options):
    used = []
    step = getattr(FVHD, "_FVHD__force_directed_step")

    def traced(self, *args):
        used.append(self._step_size)
        return step(self, *args)

    monkeypatch.setattr(FVHD, "_FVHD__force_directed_step", traced)
    torch.manual_seed(0)
    FVHD(nn=3, epochs=EPOCHS, verbose=False, **options).fit_transform(X)
    return np.array(used)


def test_step_factors_start_at_one():
    assert [factor(0.0) for factor in STEP_FACTORS.values()] == pytest.approx([1, 1, 1])


def test_step_factors_at_the_midpoint_and_end():
    assert STEP_FACTORS["linear"](0.5) == pytest.approx(0.5)
    assert STEP_FACTORS["cosine"](0.5) == pytest.approx(0.5)
    assert STEP_FACTORS["cosine"](0.25) > STEP_FACTORS["linear"](0.25)
    assert STEP_FACTORS["linear"](1.0) == pytest.approx(0)
    assert STEP_FACTORS["cosine"](1.0) == pytest.approx(0)
    assert STEP_FACTORS["constant"](1.0) == 1


def test_fit_follows_the_linear_schedule(monkeypatch, X):
    used = step_sizes_used(monkeypatch, X, schedule="linear", eta=0.4)

    np.testing.assert_allclose(used, 0.4 * (1 - np.arange(EPOCHS) / EPOCHS))


def test_fit_keeps_a_constant_step_size(monkeypatch, X):
    used = step_sizes_used(monkeypatch, X, schedule="constant", eta=0.1)

    np.testing.assert_allclose(used, 0.1)


@pytest.mark.parametrize("schedule", ["linear", "cosine", "constant", "autoadapt"])
def test_fit_does_not_change_the_eta_parameter(X, schedule):
    options: dict[str, Any] = {"schedule": schedule}
    model = FVHD(nn=3, epochs=EPOCHS, eta=0.3, verbose=False, **options)
    model.fit_transform(X)

    assert model.eta == 0.3


def test_linear_schedule_is_the_default_everywhere():
    assert FVHD().schedule == FVHDConfig().schedule == "linear"
    assert FVHD().eta == FVHDConfig().eta


def test_unknown_schedule_is_rejected(X):
    options: dict[str, Any] = {"schedule": "sometimes"}
    with pytest.raises(ValueError, match="schedule"):
        FVHD(**options).fit(X)


@pytest.mark.parametrize(("autoadapt", "schedule"), [(True, "autoadapt"), (False, "constant")])
def test_deprecated_autoadapt_selects_a_schedule(monkeypatch, X, autoadapt, schedule):
    with pytest.warns(FutureWarning, match="schedule"):
        deprecated = step_sizes_used(monkeypatch, X, autoadapt=autoadapt)

    np.testing.assert_array_equal(deprecated, step_sizes_used(monkeypatch, X, schedule=schedule))


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("schedule", ["linear", "autoadapt"])
def test_no_warning_without_autoadapt(X, schedule):
    FVHD(epochs=1, verbose=False, schedule=schedule).fit(X)


def test_schedule_survives_clone():
    assert clone(FVHD(schedule="cosine")).schedule == "cosine"
