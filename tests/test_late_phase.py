import numpy as np
import pytest
import torch

from fvhd import FVHD, engine
from fvhd.engine import TAIL, Backend, force_step
from fvhd.spread import bounds

X = np.random.default_rng(0).normal(size=(80, 5)).astype(np.float32)


def test_the_late_phase_keeps_every_edge_and_marks_the_returned_ones():
    model = FVHD(nn=5, verbose=False)
    nn_idx, mutual_idx, _ = model._compute_graphs(X)
    graph = model._device_graph(nn_idx, mutual_idx, None, Backend("cpu", compile=False))
    mutual = np.asarray(mutual_idx != np.arange(len(X))[:, None])
    assert graph.late_neighbors is not None and graph.reactions is not None

    assert mutual.any() and not mutual.all()
    np.testing.assert_array_equal(graph.late_neighbors.T, nn_idx)
    np.testing.assert_array_equal(graph.reactions.T, mutual)


def test_a_one_way_edge_pulls_only_its_own_point():
    x = torch.tensor([[0.0, 0.0], [3.0, 4.0]], dtype=torch.float64)
    neighbors = torch.tensor([[1, 1]])
    params = torch.tensor([0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 2.0, 0.5], dtype=torch.float64)
    _, velocity, *_ = force_step(
        x,
        torch.zeros_like(x),
        torch.tensor(0.0),
        torch.zeros(10),
        neighbors,
        torch.tensor([[1, 0]]),
        torch.ones((1, 2), dtype=torch.float64),
        torch.arange(1),
        torch.tensor([[0.8, 1.0]], dtype=torch.float64),
        params,
        kernel="stress",
        late=True,
        limit=False,
        autoadapt=False,
        per_column=False,
        reactions=torch.tensor([[False, True]]),
    )

    pull = 0.5 * 0.8 * 2.0 / 5.0
    torch.testing.assert_close(
        velocity[0], pull * torch.tensor([3.0, 4.0], dtype=torch.float64) / 5
    )
    torch.testing.assert_close(velocity[1], torch.zeros(2, dtype=torch.float64))


@pytest.mark.parametrize("late_epochs", [4, 12])
def test_the_tail_is_a_share_of_the_layout_at_the_start_of_the_late_phase(monkeypatch, late_epochs):
    tails = []
    original = engine.force_step

    def traced(x, *args, **options):
        if options["late"] and not tails:
            low, high = bounds(x)
            tails.append((float(args[8][6]), float(TAIL * (high - low).max())))
        return original(x, *args, **options)

    monkeypatch.setattr(engine, "force_step", traced)
    FVHD(epochs=8, mutual_neighbors_epochs=late_epochs, compile=False, verbose=False).fit(X)

    found, expected = tails[0]
    assert found == pytest.approx(expected) and found > 0


def test_the_reported_loss_stays_finite_when_the_late_phase_starts(capsys):
    FVHD(epochs=200, mutual_neighbors_epochs=100, compile=False, random_state=0).fit(X)

    losses = [float(part.split()[0]) for part in capsys.readouterr().out.split("loss: ")[1:]]
    assert len(losses) == 2 and np.isfinite(losses).all()
