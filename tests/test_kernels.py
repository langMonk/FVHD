import numpy as np
import pytest
import torch
from sklearn.datasets import make_blobs

from fvhd import FVHD

X = make_blobs(300, n_features=6, centers=4, random_state=0)[0].astype(np.float32)


def neighbor_and_random_distances(embedding, model):
    nn_idx = model._compute_graphs(X)[0]
    rows = np.arange(len(X))[:, None]
    neighbors = np.linalg.norm(embedding[rows] - embedding[nn_idx], axis=-1).mean()
    pairs = np.random.default_rng(1).integers(0, len(X), (2, 2000))
    random = np.linalg.norm(embedding[pairs[0]] - embedding[pairs[1]], axis=-1).mean()
    return neighbors, random


@pytest.mark.parametrize("kernel", ["stress", "cauchy"])
@pytest.mark.parametrize("rn_targets", ["distance", "unit"])
@pytest.mark.parametrize("optimizer", [None, torch.optim.Adam])
def test_every_combination_places_neighbours_closer_than_random_pairs(
    kernel, rn_targets, optimizer
):
    model = FVHD(
        epochs=1000,
        verbose=False,
        random_state=0,
        kernel=kernel,
        rn_targets=rn_targets,
        optimizer=optimizer,
        optimizer_kwargs={"lr": 0.1} if optimizer else None,
    )
    embedding = model.fit_transform(X)

    assert np.isfinite(embedding).all()
    neighbors, random = neighbor_and_random_distances(embedding, model)
    assert neighbors < 0.5 * random


def test_cauchy_kernel_spreads_the_embedding_wider_than_stress():
    spreads = {
        kernel: FVHD(epochs=300, verbose=False, random_state=0, kernel=kernel)
        .fit_transform(X)
        .std()
        for kernel in ("stress", "cauchy")
    }

    assert spreads["cauchy"] > 2 * spreads["stress"]
