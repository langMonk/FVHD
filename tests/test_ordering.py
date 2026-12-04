import numpy as np
import pytest
from sklearn.datasets import load_digits
from sklearn.neighbors import KNeighborsClassifier

from fvhd import FVHD
from fvhd.knn.ordering import Relabelling


def ring(n_points, rng):
    labels = rng.permutation(n_points)
    steps = np.array([-2, -1, 1, 2])
    neighbors = np.empty((n_points, len(steps)), dtype=np.int64)
    neighbors[labels] = labels[(np.arange(n_points)[:, None] + steps) % n_points]
    return neighbors


def test_relabelling_keeps_every_edge_and_restores_the_order():
    rng = np.random.default_rng(0)
    neighbors = ring(1000, rng)
    relabelling = Relabelling(neighbors)
    relabelled = relabelling.graph(neighbors)

    np.testing.assert_array_equal(relabelling.order[relabelled], neighbors[relabelling.order])
    values = rng.normal(size=(1000, 2))
    np.testing.assert_array_equal(relabelling.restore(relabelling.rows(values)), values)


def test_relabelling_brings_neighbours_together():
    neighbors = ring(10_000, np.random.default_rng(0))
    relabelled = Relabelling(neighbors).graph(neighbors)
    gap = np.abs(relabelled - np.arange(len(neighbors))[:, None])

    assert gap.max() < 10
    assert np.median(np.abs(neighbors - np.arange(len(neighbors))[:, None])) > 1000


@pytest.mark.parametrize("options", [{}, {"shared_neighbors": 15}, {"rn_targets": "unit"}])
def test_a_relabelled_fit_returns_points_in_their_order(monkeypatch, options):
    data = load_digits()
    init = np.random.default_rng(0).normal(size=(len(data.data), 2))

    def purity():
        model = FVHD(verbose=False, random_state=0, init=init, **options)
        embedding = model.fit_transform(data.data)
        return KNeighborsClassifier(10).fit(embedding, data.target).score(embedding, data.target)

    plain = purity()
    monkeypatch.setattr("fvhd.fvhd.REORDER_AFTER", 0)

    assert abs(purity() - plain) < 0.01
