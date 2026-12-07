import sys
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from types import ModuleType
from typing import Any

import numpy as np
import torch
from joblib import effective_n_jobs
from torch import Tensor

from . import cuda, gpu, metal, native
from .sampling import PartnerSampler, ShiftSampler, shifted_partners
from .spread import DensityField, bounds, field_force
from .stress import Kernel, stress

EPS = 1e-8
NO_FIELD = (np.zeros((2, 1, 1), np.float32), np.zeros(3, np.float32), False)
SPEED_HISTORY = 10
MIN_ETA = 0.01
MAX_ETA = 0.5
ETA_CHANGE = 1.01
RECOMPILE_LIMIT = 64
COMPILE_AFTER = 3e8
COMPILE_AFTER_LOADED = 1e8
MAX_UNROLLED_SUM = 64
NATIVE_AFTER = 1e7
MPS_AFTER = 8e8
TAIL = 0.08


@dataclass(frozen=True)
class Motion:
    momentum: float = 0.9
    gain: float = 0.3
    max_speed: float | None = 1.0
    damping: float = 0.95
    push_memory: float = 0.9
    one_way: float = 0.25


@dataclass
class DeviceGraph:
    neighbors: Tensor
    late_neighbors: Tensor | None = None
    weights: Tensor | None = None
    reactions: Tensor | None = None


def pair_differences(x: Tensor, index: Tensor) -> Tensor:
    return x - x.index_select(0, index.reshape(-1)).view(*index.shape, x.shape[-1])


def pair_distances(x: Tensor, index: Tensor) -> Tensor:
    return torch.linalg.vector_norm(pair_differences(x, index) + EPS, dim=-1)


def pull(near: Tensor, weights: Tensor | None, kernel: Kernel, late: bool, tail: Tensor) -> Tensor:
    if late:
        strength = (tail / near).clamp(max=1) / near
    elif kernel == "cauchy":
        strength = 2 / (2 + near.square())
    else:
        strength = torch.ones_like(near)
    return strength if weights is None else weights * strength


def edge_weights(weights: Tensor | None, reactions: Tensor | None, one_way: Tensor):
    """An edge whose neighbour does not return it pulls with `one_way` times its weight."""
    if reactions is None:
        return weights
    single = torch.where(reactions, 1.0, one_way)
    return single if weights is None else weights * single


def push(far: Tensor, targets: Tensor | None, c: Tensor, kernel: Kernel) -> Tensor:
    if kernel == "cauchy":
        squared = far.square()
        return -2 * c / ((1 + squared) * (2 + squared))
    return c * (far - (1 if targets is None else targets)) / far


def chosen_partners(
    pool: Tensor, pool_targets: Tensor, rows: Tensor, shifted: bool
) -> tuple[Tensor, Tensor | None]:
    if shifted:
        return shifted_partners(pool, pool_targets, rows), None
    return pool.index_select(0, rows), pool_targets.index_select(0, rows)


def add_reactions(total: Tensor, pairs: Tensor, index: Tensor, per_column: bool) -> Tensor:
    if per_column:
        rows = index[..., None].expand_as(pairs)
        return total + torch.zeros_like(pairs).scatter_add_(1, rows, pairs).sum(0)
    return total.index_add_(0, index.reshape(-1), pairs.reshape(-1, pairs.shape[-1]))


def pair_forces(x: Tensor, index: Tensor, strength: Callable[[Tensor], Tensor]) -> Tensor:
    diffs = pair_differences(x, index)
    distances = torch.linalg.vector_norm(diffs, dim=-1) + EPS
    return diffs * strength(distances)[..., None]


def adapt(eta: Tensor, speeds: Tensor, top_speed: Tensor, mean_square: Tensor, late: bool):
    """New step size from the fastest point and the mean squared speed of this epoch."""
    speeds = torch.cat([speeds[1:], top_speed.reshape(1)])
    typical = speeds.mean()
    spread = 10 * mean_square.sqrt()
    if late:
        factor = torch.full_like(eta, 1 / ETA_CHANGE)
    else:
        rising = torch.where(typical < spread, ETA_CHANGE, 1.0)
        factor = torch.where(typical > spread, 1 / ETA_CHANGE, rising)
    return (eta * factor).clamp(MIN_ETA, MAX_ETA), speeds


def force_step(
    x: Tensor,
    velocity: Tensor,
    eta: Tensor,
    speeds: Tensor,
    neighbors: Tensor,
    pool: Tensor,
    pool_targets: Tensor,
    rows: Tensor,
    weights: Tensor | None,
    params: Tensor,
    kernel: Kernel,
    late: bool,
    limit: bool,
    autoadapt: bool,
    per_column: bool,
    shifted: bool = False,
    pushes: Tensor | None = None,
    field: Tensor | None = None,
    frame: Tensor | None = None,
    reactions: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None]:
    """One epoch. With `shifted`, pool, pool_targets and rows are a ShiftSampler's inputs.
    In the late phase the random pairs push with their running average, kept in `pushes`,
    and the pull is constant up to the distance `tail`, then falls as 1/distance.
    A density `field` on the grid `frame` pushes points out of crowded places. An edge
    pulls its neighbour back only where `reactions` is set."""
    momentum, gain, c, max_speed, damping, memory, tail, one_way = params.unbind()
    partners, targets = chosen_partners(pool, pool_targets, rows, shifted)
    weights = edge_weights(weights, reactions, one_way)
    near = pair_forces(x, neighbors, lambda d: pull(d, weights, kernel, late, tail))
    far = pair_forces(x, partners, lambda d: push(d, targets, c, kernel))
    reacting = near if reactions is None else near * reactions[..., None]
    reaction = add_reactions(torch.zeros_like(x), reacting, neighbors, per_column)
    if late and pushes is not None:
        pushed = far.sum(0) - add_reactions(torch.zeros_like(x), far, partners, per_column)
        pushes = memory * pushes + (1 - memory) * pushed
        net = near.sum(0) - reaction + pushes
    else:
        reaction = add_reactions(reaction, far, partners, per_column)
        net = near.sum(0) + far.sum(0) - reaction
    if field is not None and frame is not None:
        net = net + field_force(field, frame, x)

    velocity = momentum * velocity - gain * net
    speed = torch.linalg.vector_norm(velocity, dim=-1, keepdim=True)
    if limit:
        velocity = velocity * (max_speed / (speed + EPS)).clamp(max=1.0)
    x = x + eta * velocity
    if autoadapt:
        mean_square = velocity.square().sum(-1).mean()
        eta, speeds = adapt(eta, speeds, speed.max(), mean_square, late)
    if limit:
        velocity = velocity * damping
    return x, velocity, eta, speeds, pushes


def runs_kernel(kernels: ModuleType, compile: bool | None, dims: int) -> bool:
    return compile is not False and dims in kernels.DIMENSIONS and kernels.available()


def pick_device(
    device: str, point_epochs: float, compile: bool | None = None, dims: int = 2
) -> str:
    """'auto' takes CUDA if present, else MPS if it runs the Metal kernel, which beats the
    CPU at any size, or once torch.compile repays its time; else the CPU."""
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if runs_kernel(metal, compile, dims):
        return "mps"
    mps_after = MPS_AFTER if native.numba_installed() else NATIVE_AFTER
    if torch.backends.mps.is_available() and point_epochs >= mps_after:
        return "mps"
    return "cpu"


def worth_compiling(device: torch.device, point_epochs: float) -> bool:
    if device.type != "mps":
        return False
    loaded = "torch._dynamo" in sys.modules
    return point_epochs >= (COMPILE_AFTER_LOADED if loaded else COMPILE_AFTER)


class Backend:
    def __init__(self, device: str, compile: bool | None = None, point_epochs: float = 0) -> None:
        self.device = torch.device(device)
        self.per_column = self.device.type == "cpu"
        self.index_dtype = torch.int64 if self.per_column else torch.int32
        if compile is None:
            compile = worth_compiling(self.device, point_epochs)
        self.compiled = compile
        self._step: Callable = force_step
        if compile:
            # Shapes stay static: a symbolic point count makes every index computation slower.
            self._step = torch.compile(
                force_step,
                dynamic=False,
                options={"unroll_reductions_threshold": MAX_UNROLLED_SUM + 1},
            )

    def step(
        self, *args: Any, may_compile: bool = False, **options: Any
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None]:
        options["per_column"] = self.per_column
        if self._step is force_step:
            return force_step(*args, **options)
        try:
            if not may_compile:
                return self._step(*args, **options)
            with torch._dynamo.config.patch(recompile_limit=RECOMPILE_LIMIT):
                return self._step(*args, **options)
        except Exception as error:
            warnings.warn(
                f"torch.compile failed on {self.device.type}, running without it: {error}",
                stacklevel=3,
            )
            self._step = force_step
            return force_step(*args, **options)

    def sync(self) -> None:
        if self.device.type == "cuda":
            cuda.synchronize(self.device)
        elif self.device.type == "mps":
            metal.synchronize(self.device)


class NativeBackend:
    """CPU backend that runs fvhd.native's kernel on Numba threads."""

    device = torch.device("cpu")
    index_dtype = torch.int64
    per_column = False
    compiled = True

    def __init__(self, n_jobs: int | None = -1) -> None:
        wanted = native.all_threads() if n_jobs == -1 else effective_n_jobs(n_jobs)
        self.threads = min(wanted, native.thread_limit())
        self._fallback: Backend | None = None
        self._graphs: dict[tuple, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        self._inverses: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._buffers: tuple[np.ndarray, ...] = ()

    def step(
        self,
        x: Tensor,
        velocity: Tensor,
        eta: Tensor,
        speeds: Tensor,
        neighbors: Tensor,
        pool: Tensor,
        pool_targets: Tensor,
        rows: Tensor,
        weights: Tensor | None,
        params: Tensor,
        *,
        kernel: Kernel,
        late: bool,
        limit: bool,
        autoadapt: bool,
        shifted: bool = False,
        pushes: Tensor | None = None,
        field: Tensor | None = None,
        frame: Tensor | None = None,
        reactions: Tensor | None = None,
        may_compile: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None]:
        if self._fallback is not None:
            return self._fallback.step(
                x,
                velocity,
                eta,
                speeds,
                neighbors,
                pool,
                pool_targets,
                rows,
                weights,
                params,
                kernel=kernel,
                late=late,
                limit=limit,
                autoadapt=autoadapt,
                shifted=shifted,
                pushes=pushes,
                field=field,
                frame=frame,
                reactions=reactions,
            )
        try:
            return self._step(
                x,
                velocity,
                eta,
                speeds,
                neighbors,
                pool,
                pool_targets,
                rows,
                weights,
                params,
                kernel,
                late,
                autoadapt,
                shifted,
                pushes,
                field,
                frame,
                reactions,
            )
        except Exception as error:
            warnings.warn(f"The Numba kernel failed, running without it: {error}", stacklevel=3)
            self._fallback = Backend("cpu", compile=False)
            return self.step(
                x,
                velocity,
                eta,
                speeds,
                neighbors,
                pool,
                pool_targets,
                rows,
                weights,
                params,
                kernel=kernel,
                late=late,
                limit=limit,
                autoadapt=autoadapt,
                shifted=shifted,
                pushes=pushes,
                field=field,
                frame=frame,
                reactions=reactions,
            )

    def _step(
        self,
        x,
        velocity,
        eta,
        speeds,
        neighbors,
        pool,
        pool_targets,
        rows,
        weights,
        params,
        kernel,
        late,
        autoadapt,
        shifted,
        pushes,
        field,
        frame,
        reactions,
    ):
        import numba

        numba.set_num_threads(self.threads)
        positions = x.numpy()
        out, speed, squared = self._work(positions)
        starts, others, pulls = self._graph(neighbors, weights, reactions, float(params[7]))
        if shifted:
            order, position = pool.numpy(), pool_targets.numpy()
            partners, targets = np.zeros((1, 1), np.int64), np.zeros((1, 1), np.float32)
            inverse = np.zeros((1, 2), np.int64), np.zeros((1, 1), np.int32)
        else:
            order = position = np.zeros(1, np.int64)
            partners, targets = pool.numpy(), pool_targets.numpy()
            inverse = self._inverse(pool)
        momentum, gain, c, max_speed, damping, memory, tail, _ = params.tolist()
        average = late and pushes is not None
        native.epoch(
            positions,
            out,
            velocity.numpy(),
            starts,
            others,
            pulls,
            kernel == "cauchy",
            late,
            shifted,
            partners,
            targets,
            rows.numpy(),
            *inverse,
            order,
            position,
            pushes.numpy() if average else np.zeros((1, positions.shape[1]), np.float32),
            average,
            memory,
            *(NO_FIELD if field is None else (field.numpy(), frame.numpy(), True)),
            c,
            tail,
            momentum,
            gain,
            max_speed,
            damping,
            float(eta),
            speed,
            squared,
        )
        if autoadapt:
            top_speed = torch.tensor(speed.max())
            eta, speeds = adapt(eta, speeds, top_speed, torch.tensor(squared.mean()), late)
        return torch.from_numpy(out), velocity, eta, speeds, pushes

    def _work(self, positions: np.ndarray) -> tuple[np.ndarray, ...]:
        if not self._buffers or self._buffers[0].shape != positions.shape:
            n_points = len(positions)
            self._buffers = (
                np.empty_like(positions),
                np.empty_like(positions),
                np.empty(n_points, np.float32),
                np.empty(n_points, np.float32),
            )
        first, second, speed, squared = self._buffers
        out = second if positions.ctypes.data == first.ctypes.data else first
        return out, speed, squared

    def _graph(
        self, neighbors: Tensor, weights: Tensor | None, reactions: Tensor | None, one_way: float
    ):
        key = (
            *(0 if t is None else t.data_ptr() for t in (neighbors, weights, reactions)),
            one_way,
        )
        if key not in self._graphs:
            arrays = (None if t is None else t.numpy() for t in (weights, reactions))
            self._graphs[key] = native.pull_graph(neighbors.numpy(), *arrays, one_way)
        return self._graphs[key]

    def _inverse(self, pool: Tensor) -> tuple[np.ndarray, np.ndarray]:
        if pool.data_ptr() not in self._inverses:
            self._inverses[pool.data_ptr()] = native.inverse_pool(pool.numpy())
        return self._inverses[pool.data_ptr()]

    def sync(self) -> None:
        pass


class KernelBackend:
    """GPU backend that runs one epoch as one kernel, fvhd.metal's or fvhd.cuda's."""

    index_dtype = torch.int32
    per_column = False
    compiled = True

    def __init__(self, device: str, kernels: ModuleType, name: str) -> None:
        self.device = torch.device(device)
        self.kernels = kernels
        self.name = name
        self._fallback: Backend | None = None
        self._graphs: dict[tuple[int, ...], tuple[Tensor, ...]] = {}
        self._pools: dict[int, tuple[Tensor, Tensor]] = {}
        self._buffers: tuple[Tensor, ...] = ()

    @cached_property
    def _unused(self) -> dict[torch.dtype, Tensor]:
        return {
            dtype: torch.zeros(1, dtype=dtype, device=self.device)
            for dtype in (torch.int32, torch.int64, torch.float32, torch.uint8)
        }

    def step(
        self,
        x: Tensor,
        velocity: Tensor,
        eta: Tensor,
        speeds: Tensor,
        neighbors: Tensor,
        pool: Tensor,
        pool_targets: Tensor,
        rows: Tensor,
        weights: Tensor | None,
        params: Tensor,
        *,
        kernel: Kernel,
        late: bool,
        limit: bool,
        autoadapt: bool,
        shifted: bool = False,
        pushes: Tensor | None = None,
        field: Tensor | None = None,
        frame: Tensor | None = None,
        reactions: Tensor | None = None,
        may_compile: bool = False,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor | None]:
        arguments = (x, velocity, eta, speeds, neighbors, pool, pool_targets, rows, weights, params)
        options: dict[str, Any] = {
            "kernel": kernel,
            "late": late,
            "limit": limit,
            "autoadapt": autoadapt,
            "shifted": shifted,
            "pushes": pushes,
            "field": field,
            "frame": frame,
            "reactions": reactions,
        }
        if self._fallback is None:
            try:
                return self._step(*arguments, **options)
            except Exception as error:
                message = f"The {self.name} kernel failed, running without it: {error}"
                warnings.warn(message, stacklevel=3)
                self._fallback = Backend(str(self.device), compile=False)
        return self._fallback.step(*arguments, **options)

    def _step(
        self,
        x,
        velocity,
        eta,
        speeds,
        neighbors,
        pool,
        pool_targets,
        rows,
        weights,
        params,
        *,
        kernel,
        late,
        limit,
        autoadapt,
        shifted,
        pushes,
        field,
        frame,
        reactions,
    ):
        n_points, dims = x.shape
        x, velocity, pool, pool_targets = (
            tensor.contiguous() for tensor in (x, velocity, pool, pool_targets)
        )
        pushes = None if pushes is None else pushes.contiguous()
        out, speed, squared = self._work(x)
        neighbors, edge_weights, returned, reverse_starts, reverse_points, reverse_weights = (
            self._graph(neighbors, weights, reactions)
        )
        unused_int, unused_float = self._unused[torch.int32], self._unused[torch.float32]
        if shifted:
            order, position, shifts = pool, pool_targets, rows
            pool, pool_targets, chosen = unused_int, unused_float, self._unused[torch.int64]
            pool_starts = pool_sources = unused_int
        else:
            pool_starts, pool_sources = self._pool(pool)
            chosen, order, position, shifts = rows.long(), unused_int, unused_int, unused_int
        average = late and pushes is not None
        spread = field is not None and frame is not None
        on_device = eta.device.type != "cpu"
        flags = sum(
            flag
            for flag, wanted in (
                (gpu.LATE, late),
                (gpu.CAUCHY, kernel == "cauchy"),
                (gpu.SHIFTED, shifted),
                (gpu.AVERAGE, average),
                (gpu.SPREAD, spread),
                (gpu.LIMIT, limit),
                (gpu.ETA_ON_DEVICE, on_device),
                (gpu.COLUMN_WEIGHTS, weights is not None and weights.shape[-1] == 1),
                (gpu.EDGE_WEIGHTS, weights is not None and weights.shape[-1] != 1),
                (gpu.ONE_WAY, reactions is not None),
            )
            if wanted
        )
        self.kernels.epoch(
            dims,
            x,
            out,
            velocity,
            pushes if average else unused_float,
            neighbors,
            edge_weights,
            returned,
            reverse_starts,
            reverse_points,
            reverse_weights,
            pool,
            pool_targets,
            pool_starts,
            pool_sources,
            chosen,
            order,
            position,
            shifts,
            field if spread else unused_float,
            frame if spread else unused_float,
            params,
            eta if on_device else unused_float,
            speed,
            squared,
            n_points,
            len(neighbors),
            len(rows),
            field.shape[-1] if spread else 0,
            flags,
            0.0 if on_device else float(eta),
            threads=n_points,
        )
        if autoadapt:
            eta, speeds = adapt(eta, speeds, speed.max(), squared.mean(), late)
        return out, velocity, eta, speeds, pushes

    def _work(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if not self._buffers or self._buffers[0].shape != x.shape:
            speed = torch.empty(len(x), device=x.device)
            positions = torch.empty_like(x), torch.empty_like(x)
            self._buffers = (*positions, speed, torch.empty_like(speed))
        first, second, speed, squared = self._buffers
        out = second if x.data_ptr() == first.data_ptr() else first
        return out, speed, squared

    def _graph(
        self, neighbors: Tensor, weights: Tensor | None, reactions: Tensor | None
    ) -> tuple[Tensor, ...]:
        key = tuple(0 if t is None else t.data_ptr() for t in (neighbors, weights, reactions))
        if key not in self._graphs:
            index = neighbors.to(torch.int32).contiguous()
            if weights is not None:
                weights = weights.to(torch.float32).contiguous()
            reverse = gpu.reverse_edges(index, weights, reactions)
            unused = self._unused[torch.float32]
            returned = self._unused[torch.uint8] if reactions is None else reactions.to(torch.uint8)
            self._graphs[key] = (index, unused if weights is None else weights, returned, *reverse)
        return self._graphs[key]

    def _pool(self, pool: Tensor) -> tuple[Tensor, Tensor]:
        if pool.data_ptr() not in self._pools:
            self._pools[pool.data_ptr()] = gpu.reverse_pool(pool)
        return self._pools[pool.data_ptr()]

    def sync(self) -> None:
        self.kernels.synchronize(self.device)


class MetalBackend(KernelBackend):
    def __init__(self, device: str = "mps") -> None:
        super().__init__(device, metal, "Metal")


class CudaBackend(KernelBackend):
    def __init__(self, device: str = "cuda") -> None:
        super().__init__(device, cuda, "CUDA")


AnyBackend = Backend | NativeBackend | KernelBackend


def make_backend(
    device: str,
    compile: bool | None,
    point_epochs: float,
    n_jobs: int | None = -1,
    dims: int = 2,
) -> AnyBackend:
    kind = torch.device(device).type
    if kind == "mps" and runs_kernel(metal, compile, dims):
        return MetalBackend(device)
    if kind == "cuda" and runs_kernel(cuda, compile, dims):
        return CudaBackend(device)
    if kind != "cpu":
        return Backend(device, compile, point_epochs)
    wanted = compile or (compile is None and point_epochs >= NATIVE_AFTER)
    if wanted and native.numba_installed() and dims in native.DIMENSIONS:
        return NativeBackend(n_jobs)
    if compile and dims not in native.DIMENSIONS:
        warnings.warn(f"The CPU kernel embeds in 2 or 3 dimensions, not {dims}", stacklevel=3)
    elif compile:
        warnings.warn("compile=True on the CPU needs numba: pip install fvhd[fast]", stacklevel=3)
    return Backend(device, compile=False)


class Engine:
    def __init__(
        self,
        backend: AnyBackend,
        positions: Tensor,
        graph: DeviceGraph,
        sampler: PartnerSampler | ShiftSampler,
        c: float,
        kernel: Kernel,
        motion: Motion,
        step_sizes: Callable[[int], float] | None,
        eta: float,
        late_start: int | None,
        spread: DensityField | None = None,
    ) -> None:
        self.backend = backend
        self.spread = spread
        self.x = positions
        self.velocity = torch.zeros_like(positions)
        self.pushes = torch.zeros_like(positions)
        self.graph = graph
        self.sampler = sampler
        self.c = c
        self.kernel = kernel
        self.limit = motion.max_speed is not None
        self.step_sizes = step_sizes
        self.late_start = None if late_start is None else max(late_start, 0)
        self.eta = torch.tensor(eta, device=positions.device)
        self.speeds = torch.zeros(SPEED_HISTORY, device=positions.device)
        values = [motion.momentum, motion.gain, c, motion.max_speed or 0.0, motion.damping]
        late = [motion.push_memory, 0.0, motion.one_way]
        self.params = torch.tensor([*values, *late], device=positions.device)
        self.first_late_params = torch.tensor([*values, 0.0, *late[1:]], device=positions.device)
        self.tail_set = False

    def in_late_phase(self, epoch: int) -> bool:
        return self.late_start is not None and epoch >= self.late_start

    def step(self, epoch: int) -> None:
        late = self.in_late_phase(epoch)
        neighbors, weights, reactions = self._edges(late)
        self.sampler.draw(epoch)
        eta = self.eta if self.step_sizes is None else torch.tensor(self.step_sizes(epoch))
        pool, pool_targets, rows = self.sampler.step_inputs()
        params = self.first_late_params if epoch == self.late_start else self.params
        field = frame = None
        if late and self.spread is not None and self.late_start is not None:
            field, frame = self.spread.update(self.x, epoch - self.late_start)
        self.x, self.velocity, eta, self.speeds, self.pushes = self.backend.step(
            self.x,
            self.velocity,
            eta,
            self.speeds,
            neighbors,
            pool,
            pool_targets,
            rows,
            weights,
            params,
            kernel=self.kernel,
            late=late,
            limit=self.limit,
            autoadapt=self.step_sizes is None,
            shifted=self.sampler.shifted,
            pushes=self.pushes,
            field=field,
            frame=frame,
            reactions=reactions,
            may_compile=epoch in (0, self.late_start),
        )
        if self.step_sizes is None:
            self.eta = eta

    def stress(self, epoch: int) -> Tensor:
        late = self.in_late_phase(epoch)
        neighbors, weights, reactions = self._edges(late)
        weights = edge_weights(weights, reactions, self.params[7])
        partners, targets = self.sampler.current()
        near = pair_distances(self.x, neighbors)
        far = pair_distances(self.x, partners)
        tail = self.params[6] if late else None
        return stress(near, far, self.c, tail, weights, self.kernel, targets) / len(self.x)

    def _edges(self, late: bool) -> tuple[Tensor, Tensor | None, Tensor | None]:
        if late and not self.tail_set:
            low, high = bounds(self.x)
            self.params[6] = self.first_late_params[6] = TAIL * (high - low).max()
            self.tail_set = True
        graph = self.graph
        if late and graph.late_neighbors is not None:
            return graph.late_neighbors, graph.weights, graph.reactions
        return graph.neighbors, graph.weights, None
