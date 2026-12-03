from typing import Any

import numpy as np
import pytest
import torch
from sklearn.base import clone
from sklearn.decomposition import PCA

from fvhd import FVHD

OPTIMIZERS = [None, torch.optim.Adam]


@pytest.fixture
def X():
    return np.random.default_rng(0).normal(size=(80, 6)).astype(np.float32) * [5, 3, 1, 1, 1, 1]


def start(X, **options: Any):
    return FVHD(nn=5, epochs=0, verbose=False, **options).fit_transform(X)


def fit(model, X, seed=0):
    torch.manual_seed(seed)
    return model.fit_transform(X)


@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_default_start_is_the_scaled_principal_components(X, optimizer):
    expected = PCA(2, random_state=0).fit_transform(X)
    expected /= expected[:, 0].std()

    np.testing.assert_allclose(start(X, optimizer=optimizer), expected, atol=1e-2)


def test_duplicates_start_at_different_positions(X):
    X[:10] = X[0]

    assert len(np.unique(start(X)[:10], axis=0)) == 10


def test_random_start_ignores_the_data(X):
    positions = start(X, init="random")

    assert positions.shape == (80, 2)
    assert 0 <= positions.min() and positions.max() <= 1


@pytest.mark.parametrize("columns", [np.zeros((80, 6)), np.arange(80.0)[:, None]])
def test_start_is_random_when_pca_is_impossible(columns):
    positions = start(columns.astype(np.float32))

    assert positions.shape == (80, 2)
    assert 0 <= positions.min() and positions.max() <= 1


def test_start_is_the_given_array_and_leaves_it_unchanged(X):
    init = np.random.default_rng(1).normal(size=(80, 2))
    original = init.copy()

    np.testing.assert_allclose(start(X, init=init), init, rtol=1e-6)
    FVHD(nn=5, epochs=5, verbose=False, init=init).fit_transform(X)
    np.testing.assert_array_equal(init, original)


@pytest.mark.parametrize("init", [np.zeros((80, 3)), np.zeros((79, 2)), np.full((80, 2), np.nan)])
def test_bad_init_arrays_are_rejected(X, init):
    with pytest.raises(ValueError, match="init"):
        start(X, init=init)


def test_unknown_init_is_rejected(X):
    with pytest.raises(ValueError, match="init"):
        start(X, init="magic")


@pytest.mark.parametrize("init", ["pca", "random"])
@pytest.mark.parametrize("optimizer", OPTIMIZERS)
def test_second_fit_does_not_continue_from_the_first(X, init, optimizer):
    model = FVHD(nn=5, epochs=20, verbose=False, init=init, optimizer=optimizer)

    np.testing.assert_array_equal(fit(model, X), fit(model, X))


def test_refit_accepts_another_number_of_points(X):
    model = FVHD(nn=5, epochs=5, verbose=False)
    fit(model, X)

    assert fit(model, X[:40]).shape == (40, 2)


def test_embedding_can_seed_another_fit(X):
    first = fit(FVHD(nn=5, epochs=20, verbose=False), X)

    np.testing.assert_allclose(start(X, init=first), first, rtol=1e-6)


def test_init_array_survives_clone():
    init = np.zeros((80, 2))

    np.testing.assert_array_equal(clone(FVHD(init=init)).init, init)
