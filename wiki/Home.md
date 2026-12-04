# FVHD wiki

The [README](../README.md) covers installation, basic use and the comparison with UMAP and t-SNE. These pages hold the rest:

- [Parameters](Parameters.md): every option and its default, reproducibility, starting from an earlier embedding
- [Method](Method.md): the forces and the late phase, and the evidence behind each default and option
- [Neighbour graphs](Neighbour-graphs.md): exact and approximate search, caching, precomputed graphs and their file format
- [Performance](Performance.md): devices, compiled steps, point order, speed and memory
- [Benchmarks](Benchmarks.md): the benchmark harness, its metrics and the committed results

Numbers come from `python -m benchmarks` on an Apple M4 Max unless stated otherwise. Scores are means over 3 or 5 seeds; [Metrics](Benchmarks.md#metrics) says what each one measures.
