"""Metal kernel for Apple GPUs, in the pull form of fvhd.native: each thread sums the
forces on its own point, so no point is written by two threads and the sums always run in
the same order."""

from functools import cache

import torch
from torch import Tensor

DIMENSIONS = (2, 3)
(
    LATE,
    CAUCHY,
    SHIFTED,
    AVERAGE,
    SPREAD,
    LIMIT,
    ETA_ON_DEVICE,
    COLUMN_WEIGHTS,
    EDGE_WEIGHTS,
    ONE_WAY,
) = (1 << bit for bit in range(10))

SOURCE = """
#include <metal_stdlib>
using namespace metal;

constant float EPS = 1e-8f;
constant float UNITS = 16777216.0f;
constant int LATE = 1, CAUCHY = 2, SHIFTED = 4, AVERAGE = 8, SPREAD = 16, LIMIT = 32,
             ETA_ON_DEVICE = 64, COLUMN_WEIGHTS = 128, EDGE_WEIGHTS = 256, ONE_WAY = 512;

template <typename V>
inline V pull(V d, float weight, float tail, int flags) {
    if (flags & LATE) {
        float inverse = 1.0f / (length(d) + EPS);
        weight *= inverse * min(1.0f, tail * inverse);
    } else if (flags & CAUCHY) {
        float distance = length(d) + EPS;
        weight *= 2.0f / (2.0f + distance * distance);
    }
    return d * weight;
}

template <typename V>
inline V push(V d, float target, float c, int flags) {
    float distance = length(d) + EPS;
    if (flags & CAUCHY) {
        float squared = distance * distance;
        return d * (-2.0f * c / ((1.0f + squared) * (2.0f + squared)));
    }
    return d * (c * (distance - target) / distance);
}

inline float2 on_grid(float2 p, device const float* frame, int size) {
    float top = size - 1.001f;
    return clamp((p - float2(frame[0], frame[1])) * frame[2], 0.0f, top);
}

inline float4 bilinear(float2 u) {
    float2 t = u - floor(u);
    return float4((1.0f - t.x) * (1.0f - t.y), t.x * (1.0f - t.y), (1.0f - t.x) * t.y, t.x * t.y);
}

inline float2 field_force(
    device const float* field, device const float* frame, int size, float2 p)
{
    float2 u = on_grid(p, frame, size);
    float4 w = bilinear(u);
    uint at = uint(u.x) * size + uint(u.y), plane = size * size;
    float4 a = float4(field[at], field[at + size], field[at + 1], field[at + size + 1]);
    at += plane;
    float4 b = float4(field[at], field[at + size], field[at + 1], field[at + size + 1]);
    return float2(dot(w, a), dot(w, b));
}

template <typename V, typename P>
inline void step(
    uint i,
    device const P* x, device P* x_out, device P* velocity, device P* pushes,
    device const int* neighbors, device const float* weights, device const uchar* returned,
    device const int* reverse_starts, device const int* reverse_points,
    device const float* reverse_weights,
    device const int* pool, device const float* targets,
    device const int* pool_starts, device const int* pool_sources, device const long* rows,
    device const int* order, device const int* position, device const int* shifts,
    device const float* field, device const float* frame,
    device const float* params, device const float* eta_on_device,
    device float* speed, device float* squared,
    int n, int k, int count, int size, int flags, float eta)
{
    if ((int)i >= n) return;
    V xi = V(x[i]);
    V force = V(0.0f);
    float tail = params[6];
    for (int r = 0; r < k; ++r) {
        uint e = r * n + i;
        float weight = (flags & EDGE_WEIGHTS) ? weights[e]
                     : (flags & COLUMN_WEIGHTS) ? weights[r] : 1.0f;
        if ((flags & ONE_WAY) && !returned[e]) weight *= params[7];
        force += pull(xi - V(x[neighbors[e]]), weight, tail, flags);
    }
    bool weighted = flags & (EDGE_WEIGHTS | COLUMN_WEIGHTS);
    for (int s = reverse_starts[i]; s < reverse_starts[i + 1]; ++s) {
        float weight = weighted ? reverse_weights[s] : 1.0f;
        force += pull(xi - V(x[reverse_points[s]]), weight, tail, flags);
    }

    float c = params[2];
    V shove = V(0.0f);
    for (int pick = 0; pick < count; ++pick) {
        if (flags & SHIFTED) {
            int shift = shifts[pick];
            int ahead = order[(position[i] + shift) % n];
            int behind = order[(position[i] - shift + n) % n];
            shove += push(xi - V(x[ahead]), 1.0f, c, flags);
            shove += push(xi - V(x[behind]), 1.0f, c, flags);
        } else {
            uint base = uint(rows[pick]) * n;
            uint starts = uint(rows[pick]) * (n + 1) + i;
            shove += push(xi - V(x[pool[base + i]]), targets[base + i], c, flags);
            for (int s = pool_starts[starts]; s < pool_starts[starts + 1]; ++s) {
                int source = pool_sources[base + s];
                shove += push(xi - V(x[source]), targets[base + source], c, flags);
            }
        }
    }
    if (flags & AVERAGE) {
        shove = params[5] * V(pushes[i]) + (1.0f - params[5]) * shove;
        pushes[i] = P(shove);
    }
    force += shove;
    if (flags & SPREAD) {
        float2 extra = field_force(field, frame, size, float2(xi.x, xi.y));
        force.x += extra.x;
        force.y += extra.y;
    }

    V v = params[0] * V(velocity[i]) - params[1] * force;
    float moved = length(v);
    speed[i] = moved;
    if (flags & LIMIT) v *= min(1.0f, params[3] / (moved + EPS));
    squared[i] = dot(v, v);
    x_out[i] = P(xi + ((flags & ETA_ON_DEVICE) ? eta_on_device[0] : eta) * v);
    velocity[i] = P((flags & LIMIT) ? v * params[4] : v);
}

#define EPOCH(NAME, V, P)                                                                   \\
kernel void NAME(                                                                           \\
    device const P* x, device P* x_out, device P* velocity, device P* pushes,              \\
    device const int* neighbors, device const float* weights,                              \\
    device const uchar* returned,                                                          \\
    device const int* reverse_starts, device const int* reverse_points,                    \\
    device const float* reverse_weights,                                                   \\
    device const int* pool, device const float* targets,                                   \\
    device const int* pool_starts, device const int* pool_sources, device const long* rows,\\
    device const int* order, device const int* position, device const int* shifts,        \\
    device const float* field, device const float* frame,                                  \\
    device const float* params, device const float* eta_on_device,                        \\
    device float* speed, device float* squared,                                            \\
    constant int& n, constant int& k, constant int& count, constant int& size,             \\
    constant int& flags, constant float& eta,                                              \\
    uint i [[thread_position_in_grid]])                                                    \\
{                                                                                           \\
    step<V, P>(i, x, x_out, velocity, pushes, neighbors, weights, returned, reverse_starts, \\
               reverse_points, reverse_weights, pool, targets, pool_starts, pool_sources,   \\
               rows, order, position, shifts, field, frame, params, eta_on_device, speed,   \\
               squared, n, k, count, size, flags, eta);                                     \\
}

EPOCH(epoch2, float2, float2)
EPOCH(epoch3, float3, packed_float3)

kernel void splat_points(
    device const float2* x, device const float* frame, device atomic_uint* words,
    constant int& size, constant int& n, uint i [[thread_position_in_grid]])
{
    if ((int)i >= n) return;
    float2 u = on_grid(x[i], frame, size);
    float4 w = bilinear(u);
    uint at = uint(u.x) * size + uint(u.y), plane = size * size;
    uint4 nodes = uint4(at, at + size, at + 1, at + size + 1);
    for (int c = 0; c < 4; ++c) {
        uint add = uint(w[c] * UNITS + 0.5f);
        uint low = atomic_fetch_add_explicit(&words[nodes[c]], add, memory_order_relaxed);
        if (low > 0xffffffffu - add) {
            atomic_fetch_add_explicit(&words[plane + nodes[c]], 1u, memory_order_relaxed);
        }
    }
}

kernel void density(
    device const uint* words, device float* out, constant int& m,
    uint i [[thread_position_in_grid]])
{
    if ((int)i >= m) return;
    out[i] = float(words[m + i]) * (4294967296.0f / UNITS) + float(words[i]) / UNITS;
}
"""


def available() -> bool:
    return hasattr(torch.mps, "compile_shader") and torch.backends.mps.is_available()


@cache
def library():
    return torch.mps.compile_shader(SOURCE)


def inverse(ends: Tensor, n_points: int, kept: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """CSR of the positions in `ends` that hold each point, in increasing order. Positions
    outside `kept` sort last, counted as zero weights: bincount on MPS fills one bucket serially."""
    ends = ends.reshape(-1)
    weights = None if kept is None else kept.reshape(-1).to(torch.float32)
    starts = torch.zeros(n_points + 1, dtype=torch.int32, device=ends.device)
    starts[1:] = torch.bincount(ends, weights, minlength=n_points).long().cumsum(0)
    if kept is not None:
        ends = torch.where(kept.reshape(-1), ends, n_points)
    return starts, torch.argsort(ends, stable=True).to(torch.int32)


def reverse_edges(
    neighbors: Tensor, weights: Tensor | None, reactions: Tensor | None = None
) -> tuple[Tensor, Tensor, Tensor]:
    """For each point, the points that list it as a neighbour where `reactions` is set,
    and those edges' weights."""
    count, n_points = neighbors.shape
    starts, slots = inverse(neighbors, n_points, reactions)
    if weights is None:
        return starts, slots % n_points, torch.zeros(1, device=neighbors.device)
    edge_weights = weights.expand(count, n_points).reshape(-1)
    return starts, slots % n_points, edge_weights[slots.long()].contiguous()


def splat(x: Tensor, frame: Tensor, size: int) -> Tensor:
    """Cloud-in-cell counts on a size x size grid, added up in 2^-24 units as 64-bit
    integers: integer sums do not depend on the order, so they repeat exactly, unlike a
    float scatter."""
    nodes = size * size
    words = torch.zeros(2 * nodes, dtype=torch.int32, device=x.device)
    library().splat_points(x.contiguous(), frame, words, size, len(x), threads=len(x))
    density = torch.empty(nodes, device=x.device)
    library().density(words, density, nodes, threads=nodes)
    return density


def reverse_pool(pool: Tensor) -> tuple[Tensor, Tensor]:
    """For each pool row, the points that have each point as their partner."""
    rows, n_points = pool.shape
    lists = [inverse(pool[row], n_points) for row in range(rows)]
    return torch.stack([s for s, _ in lists]), torch.stack([p for _, p in lists])
