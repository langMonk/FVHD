import numpy as np
import pytest
import torch

from fvhd import FVHD
from fvhd.config import FVHDConfig
from fvhd.knn import rank_weights

X = np.random.default_rng(0).normal(size=(120, 5)).astype(np.float32)


def graph_weights(monkeypatch, **options):
    captured = []
    run = FVHD._force_directed_method

    def traced(self, engine):
        captured.append(engine.graph.weights)
        return run(self, engine)

    monkeypatch.setattr(FVHD, "_force_directed_method", traced)
    FVHD(nn=4, epochs=2, verbose=False, random_state=0, **options).fit(X)
    return captured[0]


def test_weights_fall_with_the_rank_and_average_one():
    np.testing.assert_allclose(rank_weights(4, 1.0), np.array([1, 1 / 2, 1 / 3, 1 / 4]) / (25 / 48))
    np.testing.assert_array_equal(rank_weights(8, 0.0), np.ones(8))


def test_alone_they_are_one_weight_per_column(monkeypatch):
    weights = graph_weights(monkeypatch, rank_decay=0.5)

    assert weights.shape == (4, 1)
    np.testing.assert_allclose(weights[:, 0], rank_weights(4, 0.5))


def test_they_multiply_the_shared_neighbor_weights(monkeypatch):
    shared = graph_weights(monkeypatch, shared_neighbors=8)
    both = graph_weights(monkeypatch, shared_neighbors=8, rank_decay=1.0)

    expected = shared * torch.from_numpy(rank_weights(4, 1.0))[:, None]
    torch.testing.assert_close(both, expected / expected.mean())


def test_they_are_off_by_default(monkeypatch):
    assert graph_weights(monkeypatch) is None


def test_the_decay_cannot_be_negative():
    with pytest.raises(ValueError, match="greater than or equal to 0"):
        FVHDConfig(rank_decay=-1)
