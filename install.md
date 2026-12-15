# Installing FVHD

Setup instructions for a coding agent working on this repository or installing FVHD for a user. Run every command from the repository root.

## Use FVHD as a library

FVHD needs Python 3.11 or newer.

```bash
pip install "fvhd[fast]"
```

The `fast` extra adds Numba (parallel CPU kernel) and PyNNDescent (approximate neighbour search above 100,000 points). Leave it out only if the user cannot install them: results are the same, only slower.

Check the install:

```bash
python -c "import numpy as np; from fvhd import FVHD; print(FVHD(random_state=0, verbose=False).fit_transform(np.random.rand(500, 10)).shape)"
```

It prints `(500, 2)`.

## Set up the repository for development

Use [uv](https://docs.astral.sh/uv/). CI checks on Python 3.14 only, so develop on 3.14.

```bash
uv sync --python 3.14 --extra fast --group dev
```

This creates `.venv` from `uv.lock`. Run tools through `uv run`, or call them from `.venv/bin/`.

Optional groups:

- `--group benchmark`: UMAP, openTSNE and PaCMAP, for `python -m benchmarks` with reference methods.
- `--group benchmark-trimap`: TriMap. It depends on Annoy, which may build from source and then needs a C++ compiler, so install it only when the benchmark asks for TriMap.

On a Linux machine without a GPU, `uv pip install --torch-backend cpu` (as in CI) avoids downloading the CUDA build of PyTorch:

```bash
uv venv --python 3.14
uv pip install --torch-backend cpu --group dev ".[fast]"
```

## Check a change

These are the CI checks. All must pass before a pull request:

```bash
uv lock --check
uv run ruff check .
uv run ruff format --check .
uvx ty check
uv run pytest -q
```

- `uv lock --check` fails when `pyproject.toml` changed without `uv lock`. Run `uv lock` and commit `uv.lock` with it.
- `uvx ty check` runs the latest ty, like CI and the pre-commit hook. The ty pinned in `uv.lock` is older and reports a false positive in `fvhd/engine.py`, so `uv run ty check` fails.
- Fix formatting with `uv run ruff format .`; lines are at most 100 characters.
- `tests/test_packaging.py` compares the defaults in the README's options table with `fvhd/config.py`. Change both together.
- GPU tests skip themselves without hardware: MPS needs Apple silicon, CUDA needs an NVIDIA GPU and the NVRTC library (`libnvrtc.so`), which ships with the CUDA build of PyTorch. Tests that need Numba or PyNNDescent skip without the `fast` extra; install it so they run.

`uv run pre-commit install` adds the same lint and type checks as a commit hook, and `pytest` before each push.

## Benchmarks

```bash
uv run python -m benchmarks run --download --seeds 1 --datasets mnist
```

`--download` fetches missing datasets into the repository root (`mnist/`, `emnist/`, ...). Results go to `benchmark-results/`. Both are in `.gitignore`; never commit them. Only curated results belong in `benchmarks/results/`. `python -m benchmarks --help` lists the other commands (`report`, `gallery`, `speed`). Benchmark timings are only meaningful on an idle machine.

## Repository layout

- `fvhd/`: the package. `fvhd.py` is the estimator, `config.py` its options, `engine.py` the training loop; `native.py` (Numba), `metal.py` (MPS) and `cuda.py` (CUDA) are the device kernels; `knn/` is the neighbour search.
- `knn/`: deprecated alias of `fvhd.knn`, kept for old imports.
- `benchmarks/`: benchmark harness and recorded results.
- `tests/`: pytest suite.
- `main.py`: example script on MNIST, EMNIST or Fashion-MNIST; needs the `dev` group for torchvision.
