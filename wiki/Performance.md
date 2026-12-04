# Performance

After the neighbour search the fit runs on `device`. Only the graph, the start and the random pairs are copied there, not `X`, and nothing is read back until the end, except the stress that `verbose` prints every 100 epochs.

## Choosing a device

`device="auto"` takes CUDA when there is a GPU. Otherwise it takes MPS for fits of at least 8 × 10⁸ points × epochs, such as 400,000 points over 2,000 epochs, where the GPU repays the time it takes to compile, and the CPU for smaller fits. Without the `fast` extra the CPU is slower, and MPS takes over from 10⁷. The default stays `"cpu"`, where the same `random_state` gives the same embedding. The fitted `device_` holds the choice.

## CPU

With the `fast` extra the CPU runs a parallel Numba kernel. Each thread computes the forces on its own points from a list of the edges each point takes part in, so no two threads write to the same point, and any number of threads gives the same embedding. `compile=None` uses it from 10⁷ points × epochs, such as 5,000 points over 2,000 epochs, where it overtakes PyTorch. It embeds in 2 or 3 dimensions; other `n_components` use PyTorch. Its first use after installing compiles it in about 1.3 s, and later processes load it from a cache.

On Apple silicon `n_jobs=-1` uses only the performance cores. Every epoch waits for its slowest thread, and with the efficiency cores too, an epoch of 1,000,000 points took 7.5 ms instead of 6.4 ms.

## GPU

`compile` fuses each epoch into a few GPU kernels with `torch.compile`. The first fit in a process spends about 1.7 s on it, mostly importing the compiler, and each new data size or setting about 0.6 s more; PyTorch keeps compiled kernels in a cache on disk. So `compile=None` turns it on for `"mps"` only from 3 × 10⁸ points × epochs, such as 150,000 points over 2,000 epochs, or from 10⁸ once the compiler is loaded (importing `torchvision` loads it, for example). Pass `compile=True` when fitting many times in one process. If compiling fails, the fit warns and runs without it. It is off by default on `"cuda"`, where it is untested.

CUDA has not been measured, as no NVIDIA GPU was available. On one, this command reports epoch times and the peak memory from `torch.cuda.max_memory_allocated`:

```bash
uv run python -m benchmarks speed --device cuda --points 60000 1000000 10000000
```

## Point order

From 100,000 points the fit numbers the points by reverse Cuthill–McKee on the neighbour graph, so that neighbours sit close together in memory, and returns the embedding in the input order. On EMNIST ByClass (814,255 points, 50 dimensions) the order takes 0.2 s and shortens a compiled MPS epoch from 1.33 to 0.80 ms and a CPU epoch by 7%. The whole embedding on MPS takes 6.2 s instead of 6.9 s, with `cf10` 0.724 instead of 0.723. On 10,000,000 points in 100 clusters (16 dimensions) it takes about 3 s and shortens a compiled MPS epoch from 80.8 to 19.5 ms.

## Speed

Milliseconds per epoch on an Apple M4 Max (10 performance and 4 efficiency cores) with the defaults, from `python -m benchmarks speed`. Its random graphs have no locality, so the point order cannot help them:

| Device | Points | v0.2.0 | `compile=False` | `compile=True` |
|---|---|---|---|---|
| `mps` | 60,000 | 1.54 | 0.67 | 0.097 |
| `mps` | 1,000,000 | 20.7 | 5.7 | 1.74 |
| `mps` | 10,000,000 | – | 108 | 76 |
| `cpu` | 60,000 | 3.45 | 2.31 | 0.38 |
| `cpu` | 1,000,000 | 30.2 | 20.2 | 6.5 |

On the CPU `compile=True` is the Numba kernel. With 8 threads it takes 0.45 and 7.9 ms, against 2.87 and 32.7 ms for v0.2.0 on 8 threads. Compiled epochs of the late phase take about a quarter longer on MPS and 15% longer on the CPU. `rn_targets="unit"` and `kernel="cauchy"` pick their shifted pairs inside the compiled step, so they take as long as the defaults.

## Memory

At its peak a fit without compiling, which keeps more temporary tensors, held 595 MiB on MPS for 1,000,000 points and 5.4 GiB for 10,000,000: about 600 bytes per point. 256 of them are the 32 candidate random partners of each point and their target distances, which `rn_targets="unit"` does not need. CUDA holds the same tensors, so 10,000,000 points should fit on a 16 GB GPU. Velocities stay in float32: float16 would save 4 bytes per point, and a compiled epoch of 1,000,000 points took 1.42 ms instead of 1.52, within the spread between runs.

## Testing devices

On a GPU the forces on a point are added in a varying order, so a test compares devices by quality rather than by coordinates: on the digits, every device must reach the class purity and trustworthiness of the CPU within 0.01. CI runs on Ubuntu without a GPU, so the MPS and CUDA paths are tested only where one is present.

## Beyond one GPU

This is a design only. At about 600 bytes per point, 100,000,000 points need about 60 GB. The points would be split into contiguous blocks of the point order, one per GPU. Each GPU would keep the positions and velocities of its block and compute the forces on its own points in the pull form of the CPU kernel, so that no GPU writes to another's points. Each epoch the GPUs would exchange positions with an all-gather of 8 bytes per point in 2 dimensions: 800 MB for 100,000,000 points, a few milliseconds over NVLink. The random pairs need it anyway, since their partners are anywhere. With the point order most neighbours of a block are in the block itself, so the late phase, which has no random pairs, could send only the positions that other blocks need.
