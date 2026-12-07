"""Parallel CPU kernel in Numba. Each thread pulls the forces on its own points, so no
point is written by two threads and no scatter is needed."""

import importlib.util
import os
import subprocess
import sys

import numpy as np
from numpy.typing import NDArray

EPS = 1e-8


def numba_installed() -> bool:
    return importlib.util.find_spec("numba") is not None


def all_threads() -> int:
    """Performance cores on Apple silicon, where every epoch would wait for the slower
    efficiency cores; every core elsewhere."""
    if sys.platform == "darwin":
        try:
            answer = subprocess.run(
                ["sysctl", "-n", "hw.perflevel0.physicalcpu"], capture_output=True, text=True
            )
            return int(answer.stdout)
        except (OSError, ValueError):
            pass
    return os.cpu_count() or 1


def thread_limit() -> int:
    import numba

    return getattr(numba.config, "NUMBA_NUM_THREADS")  # set at import, hidden from type checkers


if numba_installed():
    from numba import njit, prange
else:  # pragma: no cover

    def njit(*args, **kwargs):
        return lambda function: function

    prange = range


@njit(cache=True)
def _sorted_by_owner(owner: NDArray, other: NDArray, weight: NDArray, n_points: int):
    starts = np.zeros(n_points + 1, dtype=np.int64)
    for edge in range(len(owner)):
        starts[owner[edge] + 1] += 1
    starts = np.cumsum(starts)
    filled = starts[:-1].copy()
    others = np.empty(len(owner), dtype=np.int32)
    weights = np.empty(len(owner), dtype=np.float32)
    for edge in range(len(owner)):
        slot = filled[owner[edge]]
        others[slot] = other[edge]
        weights[slot] = weight[edge]
        filled[owner[edge]] += 1
    return starts, others, weights


def pull_graph(
    neighbors: NDArray, weights: NDArray | None, reactions: NDArray | None = None, one_way=1.0
) -> tuple[NDArray, NDArray, NDArray]:
    """CSR of every edge each point takes part in: its own, with `one_way` times the weight
    where `reactions` is not set, and those of the points that list it where it is; self
    edges dropped."""
    count, n_points = neighbors.shape
    points = np.broadcast_to(np.arange(n_points), neighbors.shape).ravel()
    ends = neighbors.ravel()
    if weights is None:
        edge_weights = np.ones(ends.shape, np.float32)
    else:
        edge_weights = np.broadcast_to(weights, neighbors.shape).ravel()
    real = points != ends
    back, own = real, edge_weights
    if reactions is not None:
        returned = reactions.ravel().astype(bool)
        back, own = real & returned, np.where(returned, edge_weights, one_way * edge_weights)
    owner = np.concatenate([points[real], ends[back]])
    other = np.concatenate([ends[real], points[back]])
    both = np.concatenate([own[real], edge_weights[back]]).astype(np.float32)
    return _sorted_by_owner(owner, other, both, n_points)


@njit(parallel=True, cache=True)
def inverse_pool(pool: NDArray) -> tuple[NDArray, NDArray]:
    """For each pool row, the points that have each point as their partner."""
    rows, n_points = pool.shape
    starts = np.zeros((rows, n_points + 1), dtype=np.int64)
    sources = np.empty((rows, n_points), dtype=np.int32)
    for row in prange(rows):
        for point in range(n_points):
            starts[row, pool[row, point] + 1] += 1
        for point in range(n_points):
            starts[row, point + 1] += starts[row, point]
        filled = starts[row, :-1].copy()
        for point in range(n_points):
            partner = pool[row, point]
            sources[row, filled[partner]] = point
            filled[partner] += 1
    return starts, sources


DIMENSIONS = (2, 3)


@njit(inline="always")
def _offset(x, i, j, three):
    return x[i, 0] - x[j, 0], x[i, 1] - x[j, 1], x[i, 2] - x[j, 2] if three else 0.0


@njit(inline="always", fastmath=True)
def _push(x, i, j, three, target, c, cauchy):
    dx, dy, dz = _offset(x, i, j, three)
    distance = np.sqrt(dx * dx + dy * dy + dz * dz) + EPS
    if cauchy:
        squared = distance * distance
        strength = -2.0 * c / ((1.0 + squared) * (2.0 + squared))
    else:
        strength = c * (distance - target) / distance
    return strength * dx, strength * dy, strength * dz


@njit(inline="always", fastmath=True)
def _cell(frame, size, px, py):
    top = size - 1.001
    ux = min(max((px - frame[0]) * frame[2], 0.0), top)
    uy = min(max((py - frame[1]) * frame[2], 0.0), top)
    bx, by = int(ux), int(uy)
    tx, ty = ux - bx, uy - by
    return bx, by, (1.0 - tx) * (1.0 - ty), tx * (1.0 - ty), (1.0 - tx) * ty, tx * ty


@njit(cache=True)
def splat(x, frame, size):
    """Cloud-in-cell counts of the points on a size x size grid."""
    density = np.zeros((size, size), np.float32)
    for i in range(x.shape[0]):
        bx, by, w00, w10, w01, w11 = _cell(frame, size, x[i, 0], x[i, 1])
        density[bx, by] += w00
        density[bx + 1, by] += w10
        density[bx, by + 1] += w01
        density[bx + 1, by + 1] += w11
    return density


@njit(inline="always", fastmath=True)
def _field_force(field, frame, px, py):
    bx, by, w00, w10, w01, w11 = _cell(frame, field.shape[1], px, py)
    a, b = field[0], field[1]
    return (
        w00 * a[bx, by] + w10 * a[bx + 1, by] + w01 * a[bx, by + 1] + w11 * a[bx + 1, by + 1],
        w00 * b[bx, by] + w10 * b[bx + 1, by] + w01 * b[bx, by + 1] + w11 * b[bx + 1, by + 1],
    )


@njit(parallel=True, fastmath=True, cache=True)
def epoch(
    x,
    x_out,
    velocity,
    starts,
    others,
    weights,
    cauchy,
    late,
    shifted,
    pool,
    targets,
    chosen,
    inverse_starts,
    inverse_sources,
    order,
    position,
    pushes,
    average,
    memory,
    field,
    frame,
    spread,
    c,
    tail,
    momentum,
    gain,
    max_speed,
    damping,
    eta,
    speed,
    squared_speed,
):
    """One epoch in 2 or 3 dimensions; writes the new positions to x_out. `chosen` holds
    pool rows, or shifts of `order` when `shifted`. With `average`, the random pairs push
    with their running average in `pushes`. With `spread`, the density `field` on the grid
    `frame` adds its force. The late pull stays constant up to `tail`. Forces are summed in
    scalars, which the compiler keeps in registers."""
    n_points = x.shape[0]
    three = x.shape[1] == 3
    for i in prange(n_points):
        fx = fy = fz = 0.0
        for edge in range(starts[i], starts[i + 1]):
            dx, dy, dz = _offset(x, i, others[edge], three)
            strength = weights[edge]
            if late or cauchy:
                distance = np.sqrt(dx * dx + dy * dy + dz * dz) + EPS
                if late:
                    inverse = 1.0 / distance
                    strength *= inverse * min(1.0, tail * inverse)
                else:
                    strength *= 2.0 / (2.0 + distance * distance)
            fx += strength * dx
            fy += strength * dy
            fz += strength * dz

        gx = gy = gz = 0.0
        for pick in range(len(chosen)):
            if shifted:
                shift = chosen[pick]
                ahead = order[(position[i] + shift) % n_points]
                behind = order[(position[i] - shift + n_points) % n_points]
                px, py, pz = _push(x, i, ahead, three, 1.0, c, cauchy)
                qx, qy, qz = _push(x, i, behind, three, 1.0, c, cauchy)
                gx, gy, gz = gx + px + qx, gy + py + qy, gz + pz + qz
            else:
                row = chosen[pick]
                px, py, pz = _push(x, i, pool[row, i], three, targets[row, i], c, cauchy)
                gx, gy, gz = gx + px, gy + py, gz + pz
                for slot in range(inverse_starts[row, i], inverse_starts[row, i + 1]):
                    source = inverse_sources[row, slot]
                    px, py, pz = _push(x, i, source, three, targets[row, source], c, cauchy)
                    gx, gy, gz = gx + px, gy + py, gz + pz
        if average:
            gx = memory * pushes[i, 0] + (1.0 - memory) * gx
            gy = memory * pushes[i, 1] + (1.0 - memory) * gy
            pushes[i, 0], pushes[i, 1] = gx, gy
            if three:
                gz = memory * pushes[i, 2] + (1.0 - memory) * gz
                pushes[i, 2] = gz
        fx, fy, fz = fx + gx, fy + gy, fz + gz
        if spread:
            sx, sy = _field_force(field, frame, x[i, 0], x[i, 1])
            fx, fy = fx + sx, fy + sy

        vx = momentum * velocity[i, 0] - gain * fx
        vy = momentum * velocity[i, 1] - gain * fy
        vz = momentum * velocity[i, 2] - gain * fz if three else 0.0
        moved = np.sqrt(vx * vx + vy * vy + vz * vz)
        speed[i] = moved
        limited = max_speed > 0.0
        scale = min(1.0, max_speed / (moved + EPS)) if limited else 1.0
        vx, vy, vz = vx * scale, vy * scale, vz * scale
        squared_speed[i] = vx * vx + vy * vy + vz * vz
        kept = damping if limited else 1.0
        x_out[i, 0] = x[i, 0] + eta * vx
        x_out[i, 1] = x[i, 1] + eta * vy
        velocity[i, 0] = vx * kept
        velocity[i, 1] = vy * kept
        if three:
            x_out[i, 2] = x[i, 2] + eta * vz
            velocity[i, 2] = vz * kept
