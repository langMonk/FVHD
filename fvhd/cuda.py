"""CUDA kernel for NVIDIA GPUs: the Metal kernel of fvhd.metal in CUDA C++, one thread per
point. NVRTC compiles it on first use into a binary for the device itself, which the driver
loads without a toolkit and without compiling PTX of its own."""

import ctypes
import sys
from collections.abc import Sequence
from functools import cache

import torch
from torch import Tensor

DIMENSIONS = (2, 3)
THREADS = 256
UNITS = 2**24

SOURCE = r"""
typedef unsigned char uchar;

#define EPS 1e-8f
#define UNITS 16777216.0f

enum { LATE = 1, CAUCHY = 2, SHIFTED = 4, AVERAGE = 8, SPREAD = 16, LIMIT = 32,
       ETA_ON_DEVICE = 64, COLUMN_WEIGHTS = 128, EDGE_WEIGHTS = 256, ONE_WAY = 512 };

template <int D> struct Vec { float c[D]; };

template <int D> __device__ __forceinline__ Vec<D> filled(float value) {
    Vec<D> v;
    #pragma unroll
    for (int d = 0; d < D; ++d) v.c[d] = value;
    return v;
}

template <int D> __device__ __forceinline__ Vec<D> operator+(Vec<D> a, Vec<D> b) {
    #pragma unroll
    for (int d = 0; d < D; ++d) a.c[d] += b.c[d];
    return a;
}

template <int D> __device__ __forceinline__ Vec<D> operator-(Vec<D> a, Vec<D> b) {
    #pragma unroll
    for (int d = 0; d < D; ++d) a.c[d] -= b.c[d];
    return a;
}

template <int D> __device__ __forceinline__ Vec<D> operator*(float s, Vec<D> a) {
    #pragma unroll
    for (int d = 0; d < D; ++d) a.c[d] *= s;
    return a;
}

template <int D> __device__ __forceinline__ float dot(Vec<D> a, Vec<D> b) {
    float sum = 0.0f;
    #pragma unroll
    for (int d = 0; d < D; ++d) sum += a.c[d] * b.c[d];
    return sum;
}

template <int D> __device__ __forceinline__ float length(Vec<D> a) {
    return sqrtf(dot(a, a));
}

template <int D> __device__ __forceinline__ Vec<D> load(const float* p, long long i) {
    Vec<D> v;
    #pragma unroll
    for (int d = 0; d < D; ++d) v.c[d] = p[i * D + d];
    return v;
}

template <> __device__ __forceinline__ Vec<2> load<2>(const float* p, long long i) {
    float2 q = reinterpret_cast<const float2*>(p)[i];
    Vec<2> v = {{q.x, q.y}};
    return v;
}

template <int D> __device__ __forceinline__ void store(float* p, long long i, Vec<D> v) {
    #pragma unroll
    for (int d = 0; d < D; ++d) p[i * D + d] = v.c[d];
}

template <> __device__ __forceinline__ void store<2>(float* p, long long i, Vec<2> v) {
    reinterpret_cast<float2*>(p)[i] = make_float2(v.c[0], v.c[1]);
}

template <int D>
__device__ __forceinline__ Vec<D> pull(Vec<D> d, float weight, float tail, int flags) {
    if (flags & LATE) {
        float inverse = 1.0f / (length(d) + EPS);
        weight *= inverse * fminf(1.0f, tail * inverse);
    } else if (flags & CAUCHY) {
        float distance = length(d) + EPS;
        weight *= 2.0f / (2.0f + distance * distance);
    }
    return weight * d;
}

template <int D>
__device__ __forceinline__ Vec<D> push(Vec<D> d, float target, float c, int flags) {
    float distance = length(d) + EPS;
    if (flags & CAUCHY) {
        float squared = distance * distance;
        return (-2.0f * c / ((1.0f + squared) * (2.0f + squared))) * d;
    }
    return (c * (distance - target) / distance) * d;
}

__device__ __forceinline__ float2 on_grid(float px, float py, const float* frame, int size) {
    float top = size - 1.001f;
    return make_float2(fminf(fmaxf((px - frame[0]) * frame[2], 0.0f), top),
                       fminf(fmaxf((py - frame[1]) * frame[2], 0.0f), top));
}

__device__ __forceinline__ float4 bilinear(float2 u) {
    float tx = u.x - floorf(u.x), ty = u.y - floorf(u.y);
    return make_float4((1.0f - tx) * (1.0f - ty), tx * (1.0f - ty), (1.0f - tx) * ty, tx * ty);
}

__device__ __forceinline__ float corners(const float* plane, long long at, int size, float4 w) {
    return w.x * plane[at] + w.y * plane[at + size] + w.z * plane[at + 1]
         + w.w * plane[at + size + 1];
}

__device__ __forceinline__ float2 field_force(
    const float* field, const float* frame, int size, float px, float py)
{
    float2 u = on_grid(px, py, frame, size);
    float4 w = bilinear(u);
    long long at = (long long)u.x * size + (long long)u.y;
    long long plane = (long long)size * size;
    return make_float2(corners(field, at, size, w), corners(field + plane, at, size, w));
}

template <int D>
__device__ __forceinline__ void step(
    int i, const float* __restrict__ x, float* x_out, float* velocity, float* pushes,
    const int* neighbors, const float* weights, const uchar* returned,
    const int* reverse_starts, const int* reverse_points, const float* reverse_weights,
    const int* pool, const float* targets, const int* pool_starts, const int* pool_sources,
    const long long* rows, const int* order, const int* position, const int* shifts,
    const float* field, const float* frame, const float* params, const float* eta_on_device,
    float* speed, float* squared, int n, int k, int count, int size, int flags, double eta)
{
    Vec<D> xi = load<D>(x, i);
    Vec<D> force = filled<D>(0.0f);
    float tail = params[6];
    for (int r = 0; r < k; ++r) {
        long long e = (long long)r * n + i;
        float weight = (flags & EDGE_WEIGHTS) ? weights[e]
                     : (flags & COLUMN_WEIGHTS) ? weights[r] : 1.0f;
        if ((flags & ONE_WAY) && !returned[e]) weight *= params[7];
        force = force + pull<D>(xi - load<D>(x, neighbors[e]), weight, tail, flags);
    }
    bool weighted = flags & (EDGE_WEIGHTS | COLUMN_WEIGHTS);
    for (int s = reverse_starts[i]; s < reverse_starts[i + 1]; ++s) {
        float weight = weighted ? reverse_weights[s] : 1.0f;
        force = force + pull<D>(xi - load<D>(x, reverse_points[s]), weight, tail, flags);
    }

    float c = params[2];
    Vec<D> shove = filled<D>(0.0f);
    for (int pick = 0; pick < count; ++pick) {
        if (flags & SHIFTED) {
            int shift = shifts[pick];
            int ahead = order[(position[i] + shift) % n];
            int behind = order[(position[i] - shift + n) % n];
            shove = shove + push<D>(xi - load<D>(x, ahead), 1.0f, c, flags);
            shove = shove + push<D>(xi - load<D>(x, behind), 1.0f, c, flags);
        } else {
            long long base = rows[pick] * n;
            long long starts = rows[pick] * (n + 1) + i;
            shove = shove + push<D>(xi - load<D>(x, pool[base + i]), targets[base + i], c, flags);
            for (int s = pool_starts[starts]; s < pool_starts[starts + 1]; ++s) {
                int source = pool_sources[base + s];
                shove = shove + push<D>(xi - load<D>(x, source), targets[base + source], c, flags);
            }
        }
    }
    if (flags & AVERAGE) {
        shove = params[5] * load<D>(pushes, i) + (1.0f - params[5]) * shove;
        store<D>(pushes, i, shove);
    }
    force = force + shove;
    if (flags & SPREAD) {
        float2 extra = field_force(field, frame, size, xi.c[0], xi.c[1]);
        force.c[0] += extra.x;
        force.c[1] += extra.y;
    }

    Vec<D> v = params[0] * load<D>(velocity, i) - params[1] * force;
    float moved = length(v);
    speed[i] = moved;
    if (flags & LIMIT) v = fminf(1.0f, params[3] / (moved + EPS)) * v;
    squared[i] = dot(v, v);
    float eta_now = (flags & ETA_ON_DEVICE) ? eta_on_device[0] : (float)eta;
    store<D>(x_out, i, xi + eta_now * v);
    store<D>(velocity, i, (flags & LIMIT) ? params[4] * v : v);
}

#define EPOCH(NAME, D)                                                                      \
extern "C" __global__ void NAME(                                                           \
    const float* __restrict__ x, float* x_out, float* velocity, float* pushes,             \
    const int* neighbors, const float* weights, const uchar* returned,                     \
    const int* reverse_starts, const int* reverse_points, const float* reverse_weights,    \
    const int* pool, const float* targets, const int* pool_starts, const int* pool_sources,\
    const long long* rows, const int* order, const int* position, const int* shifts,       \
    const float* field, const float* frame, const float* params,                           \
    const float* eta_on_device, float* speed, float* squared,                              \
    int n, int k, int count, int size, int flags, double eta)                              \
{                                                                                           \
    int i = blockIdx.x * blockDim.x + threadIdx.x;                                         \
    if (i >= n) return;                                                                     \
    step<D>(i, x, x_out, velocity, pushes, neighbors, weights, returned, reverse_starts,   \
            reverse_points, reverse_weights, pool, targets, pool_starts, pool_sources,     \
            rows, order, position, shifts, field, frame, params, eta_on_device, speed,     \
            squared, n, k, count, size, flags, eta);                                       \
}

EPOCH(epoch2, 2)
EPOCH(epoch3, 3)

extern "C" __global__ void splat_points(
    const float* x, const float* frame, unsigned long long* words, int size, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float2 u = on_grid(x[2 * i], x[2 * i + 1], frame, size);
    float4 w = bilinear(u);
    long long at = (long long)u.x * size + (long long)u.y;
    atomicAdd(&words[at], (unsigned long long)(w.x * UNITS + 0.5f));
    atomicAdd(&words[at + size], (unsigned long long)(w.y * UNITS + 0.5f));
    atomicAdd(&words[at + 1], (unsigned long long)(w.z * UNITS + 0.5f));
    atomicAdd(&words[at + size + 1], (unsigned long long)(w.w * UNITS + 0.5f));
}
"""


def available() -> bool:
    from torch.cuda import _utils

    return (
        torch.version.cuda is not None
        and hasattr(_utils, "_cuda_load_module")
        and torch.cuda.is_available()
    )


@cache
def _nvrtc() -> ctypes.CDLL:
    major = str(torch.version.cuda).split(".")[0]
    if sys.platform == "win32":
        return ctypes.CDLL(f"nvrtc64_{major}0_0.dll")
    try:
        return ctypes.CDLL(f"libnvrtc.so.{major}")
    except OSError:
        return ctypes.CDLL("libnvrtc.so")


def _checked(result: int) -> None:
    if result:
        describe = _nvrtc().nvrtcGetErrorString
        describe.restype = ctypes.c_char_p
        raise RuntimeError(f"NVRTC failed: {describe(result).decode()}")


def _log(program: ctypes.c_void_p) -> str:
    size = ctypes.c_size_t()
    _checked(_nvrtc().nvrtcGetProgramLogSize(program, ctypes.byref(size)))
    log = ctypes.create_string_buffer(size.value)
    _checked(_nvrtc().nvrtcGetProgramLog(program, log))
    return log.value.decode()


def compile_binary(capability: tuple[int, int]) -> bytes:
    nvrtc = _nvrtc()
    program = ctypes.c_void_p()
    _checked(
        nvrtc.nvrtcCreateProgram(ctypes.byref(program), SOURCE.encode(), b"fvhd.cu", 0, None, None)
    )
    options = [b"--gpu-architecture=sm_%d%d" % capability]
    try:
        if nvrtc.nvrtcCompileProgram(
            program, len(options), (ctypes.c_char_p * len(options))(*options)
        ):
            raise RuntimeError(f"The CUDA kernel did not compile:\n{_log(program)}")
        size = ctypes.c_size_t()
        _checked(nvrtc.nvrtcGetCUBINSize(program, ctypes.byref(size)))
        binary = ctypes.create_string_buffer(size.value)
        _checked(nvrtc.nvrtcGetCUBIN(program, binary))
        return binary.raw
    finally:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(program))


@cache
def library(device: int):
    from torch.cuda._utils import _cuda_load_module

    with torch.cuda.device(device):
        return _cuda_load_module(compile_binary(torch.cuda.get_device_capability(device)))


def launch(name: str, arguments: Sequence[Tensor | int | float], threads: int) -> None:
    device = next(a.device for a in arguments if isinstance(a, Tensor))
    index = torch.cuda.current_device() if device.index is None else device.index
    with torch.cuda.device(index):
        kernel = getattr(library(index), name)
        blocks = (threads + THREADS - 1) // THREADS
        kernel(grid=(blocks, 1, 1), block=(THREADS, 1, 1), args=list(arguments))


def epoch(dims: int, *arguments: Tensor | int | float, threads: int) -> None:
    launch(f"epoch{dims}", arguments, threads)


def synchronize(device: torch.device) -> None:
    torch.cuda.synchronize(device)


def splat(x: Tensor, frame: Tensor, size: int) -> Tensor:
    """Cloud-in-cell counts on a size x size grid, added up in 2^-24 units as 64-bit
    integers, so that they repeat exactly."""
    words = torch.zeros(size * size, dtype=torch.int64, device=x.device)
    launch("splat_points", (x.contiguous(), frame.contiguous(), words, size, len(x)), len(x))
    return (words.double() / UNITS).float()
