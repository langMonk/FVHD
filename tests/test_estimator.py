from typing import Any

import numpy as np
import pytest
import torch
from sklearn.base import clone
from sklearn.utils.estimator_checks import parametrize_with_checks

from fvhd import FVHD
from fvhd.config import FVHDConfig

OPTIMIZERS = [None, torch.optim.Adam]


@pytest.fixture
def X():
    return np.random.default_rng(0).normal(size=(3000, 6)).astype(np.float32)


def fit(X, **options: Any):
    return FVHD(epochs=20, verbose=False, **options).fit_transform(X)


@parametrize_with_checks([FVHD(nn=3, epochs=5, verbose=False)])
def test_scikit_learn_conventions(estimator, check):
    check(estimator)


@pytest.mark.parametrize("init", ["pca", "random"])
@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_same_random_state_gives_the_same_embedding(X, init, optimizer):
    options: dict[str, Any] = {"init": init, "optimizer": optimizer}

    first = fit(X, random_state=3, **options)
    torch.rand(5)

    np.testing.assert_array_equal(first, fit(X, random_state=3, **options))
    assert not np.array_equal(first, fit(X, random_state=4, **options))


def test_refitting_one_estimator_is_repeatable(X):
    model = FVHD(epochs=20, verbose=False, random_state=0, schedule="autoadapt")

    np.testing.assert_array_equal(model.fit_transform(X), model.fit_transform(X))


def test_random_state_leaves_the_global_generator_alone(X):
    torch.manual_seed(0)
    expected = torch.rand(3)
    torch.manual_seed(0)
    fit(X, random_state=1)

    torch.testing.assert_close(torch.rand(3), expected)


def test_without_random_state_the_global_torch_seed_decides(X):
    torch.manual_seed(1)
    first = fit(X)
    torch.manual_seed(1)

    np.testing.assert_array_equal(first, fit(X))


def test_config_sets_every_parameter():
    config = FVHDConfig(nn=3, c=0.05, epochs=10, random_state=7, schedule="cosine")
    model = FVHD(config=config)

    assert {name: getattr(model, name) for name in FVHDConfig.model_fields} == dict(config)


def test_config_and_keyword_arguments_conflict():
    with pytest.raises(ValueError, match="not both: epochs"):
        FVHD(config=FVHDConfig(nn=3), epochs=10)


def test_config_set_after_construction_is_rejected(X):
    with pytest.raises(TypeError, match="constructor"):
        FVHD(epochs=1, verbose=False).set_params(config=FVHDConfig()).fit(X)


def test_set_params_is_used_by_fit(X):
    model = FVHD(config=FVHDConfig(nn=3, epochs=1, verbose=False)).set_params(n_components=3)

    assert model.fit_transform(X).shape == (len(X), 3)


@pytest.mark.parametrize("through_config", [False, True])
def test_mutable_parameters_survive_clone(through_config):
    parameters: dict[str, Any] = {
        "optimizer": torch.optim.Adam,
        "optimizer_kwargs": {"lr": 0.1},
        "nn": 4,
    }
    model = FVHD(config=FVHDConfig(**parameters)) if through_config else FVHD(**parameters)

    cloned = clone(model)

    assert (cloned.nn, cloned.optimizer_kwargs) == (4, {"lr": 0.1})
