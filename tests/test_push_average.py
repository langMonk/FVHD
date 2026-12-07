import numpy as np
import pytest
import torch

from fvhd import FVHD, engine
from fvhd.engine import force_step

N = 30


def step(late, pushes, memory):
    generator = torch.Generator().manual_seed(0)
    x = torch.randn((N, 2), dtype=torch.float64, generator=generator)
    neighbors = torch.randint(N, (3, N), generator=generator)
    partners = torch.randint(N, (2, N), generator=generator)
    targets = 0.5 + torch.rand((2, N), dtype=torch.float64, generator=generator)
    params = torch.tensor([0.0, 1.0, 2.0, 0.0, 1.0, memory, 1.0, 0.5], dtype=torch.float64)
    _, velocity, _, _, pushes = force_step(
        x,
        torch.zeros_like(x),
        torch.tensor(0.0),
        torch.zeros(10),
        neighbors,
        partners,
        targets,
        torch.arange(2),
        None,
        params,
        kernel="stress",
        late=late,
        limit=False,
        autoadapt=False,
        per_column=False,
        pushes=pushes,
    )
    return velocity, pushes


def test_the_late_phase_pushes_with_the_running_average():
    previous = torch.randn((N, 2), dtype=torch.float64, generator=torch.Generator().manual_seed(1))
    fresh_velocity, fresh = step(True, torch.zeros((N, 2), dtype=torch.float64), 0.0)
    velocity, average = step(True, previous, 0.9)

    torch.testing.assert_close(average, 0.9 * previous + 0.1 * fresh)
    torch.testing.assert_close(velocity - fresh_velocity, fresh - average)


def test_the_main_phase_pushes_with_this_epoch_alone():
    previous = torch.ones((N, 2), dtype=torch.float64)
    velocity, kept = step(False, previous, 0.9)

    assert kept is previous
    torch.testing.assert_close(velocity, step(False, None, 0.9)[0])


@pytest.mark.parametrize("compile", [False, True])
def test_the_average_starts_from_the_first_late_push(monkeypatch, compile):
    if compile:
        pytest.importorskip("numba")
    memories = []
    original = engine.native.epoch

    def traced(*args):
        memories.append((args[17], args[18]))
        return original(*args)

    def traced_step(*args, **options):
        memories.append((options["late"] and options["pushes"] is not None, float(args[9][5])))
        return step_function(*args, **options)

    step_function = engine.force_step
    monkeypatch.setattr(engine.native, "epoch", traced)
    monkeypatch.setattr(engine, "force_step", traced_step)
    model = FVHD(epochs=6, mutual_neighbors_epochs=3, compile=compile, verbose=False)
    model.fit(np.random.default_rng(0).normal(size=(40, 3)))

    averaged = [memory for average, memory in memories if average]
    assert [average for average, _ in memories] == [False] * 3 + [True] * 3
    assert averaged == pytest.approx([0.0, FVHD._push_memory, FVHD._push_memory])
