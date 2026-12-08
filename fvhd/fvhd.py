import warnings
from typing import Any

import numpy as np
import torch
from scipy.sparse import issparse, sparray, spmatrix
from sklearn.base import BaseEstimator
from sklearn.utils import check_random_state
from sklearn.utils.validation import check_memory, validate_data
from torch import Tensor
from torch.optim import Optimizer

from .config import FVHDConfig, RandomTargets, Schedule
from .engine import (
    AnyBackend,
    DeviceGraph,
    Engine,
    KernelBackend,
    Motion,
    NativeBackend,
    make_backend,
    pair_distances,
    pick_device,
)
from .initialization import Init, initial_positions
from .knn import (
    KnnBackend,
    drop_self,
    keep_mutual,
    largest_component_share,
    nearest_neighbors,
    rank_weights,
    resolve_backend,
    shared_neighbor_weights,
    smallest_connected_k,
    usable_neighbors,
)
from .knn.ordering import REORDER_AFTER, Relabelling
from .sampling import (
    PartnerSampler,
    ShiftSampler,
    device_generator,
    original_distances,
    random_partners,
    scaled_targets,
)
from .schedules import STEP_FACTORS
from .spread import DensityField
from .stress import Kernel, stress

Data = np.ndarray | torch.Tensor | sparray | spmatrix
MIN_COMPONENT_SHARE = 0.9
LOG_EVERY = 100


def _is_changed(value: Any, default: Any) -> bool:
    return isinstance(value, np.ndarray) or value != default


def _torch_generator(random_state: int | np.random.RandomState | None) -> torch.Generator | None:
    if random_state is None:
        return None
    seed = check_random_state(random_state).randint(np.iinfo(np.int32).max)
    return torch.Generator().manual_seed(int(seed))


class FVHD(BaseEstimator):
    """
    Fast Visualization of High-Dimensional Data (FVHD).

    Implements a force-directed graph layout algorithm for dimensionality reduction.
    """

    embedding_: np.ndarray

    _max_velocity = 1.0
    _vel_dump = 0.95
    _a = 0.9
    _b = 0.3
    _push_memory = 0.9
    _one_way = 0.25
    _spread_every = 4
    _pool_size = 32

    def __init__(
        self,
        n_components: int = 2,
        nn: int = 8,
        rn: int = 2,
        c: float | None = None,
        optimizer: type[Optimizer] | None = None,
        optimizer_kwargs: dict[str, Any] | None = None,
        epochs: int = 2000,
        eta: float = 0.2,
        device: str = "cpu",
        autoadapt: bool | None = None,
        velocity_limit: bool = True,
        verbose: bool = True,
        mutual_neighbors_epochs: int | None = 300,
        mutual_helper_factor: int = 4,
        shared_neighbors: int | None = None,
        metric: str = "euclidean",
        n_jobs: int = -1,
        config: FVHDConfig | None = None,
        schedule: Schedule = "linear",
        init: Init | np.ndarray = "pca",
        random_state: int | np.random.RandomState | None = None,
        rn_resample_every: int = 1,
        kernel: Kernel = "stress",
        rn_targets: RandomTargets = "distance",
        compile: bool | None = None,
        knn_backend: KnnBackend = "auto",
        memory: Any = None,
        rn_target_exponent: float = 1.5,
        rank_decay: float | None = None,
        spread: float | None = 0.5,
    ) -> None:
        """
        Initialize FVHD.

        Args:
            n_components (int): Target dimensionality.
            nn (int): Number of nearest neighbors.
            rn (int): Number of random neighbors.
            c (Optional[float]): Weight of the random pairs. None picks 30 for the Cauchy
                kernel, 2 for distance targets without an optimizer, and 0.1 otherwise.
            optimizer (Optional[Type[Optimizer]]): PyTorch optimizer class. It minimises
                stress / (2 * nn), so plain SGD moves each point by lr * force / nn.
            optimizer_kwargs (Dict[str, Any]): Arguments for the optimizer.
            epochs (int): Number of optimization epochs.
            eta (float): Initial learning rate.
            device (str): 'cpu', 'cuda', 'mps', or 'auto' for CUDA if present, else MPS if
                it runs the Metal kernel or the fit is large, else the CPU. The fitted
                `device_` holds the choice.
            autoadapt (Optional[bool]): Deprecated, use schedule.
            velocity_limit (bool): Enable velocity limiting.
            verbose (bool): Print progress messages.
            mutual_neighbors_epochs (Optional[int]): Length of the late phase, in which
                an edge pulls both its points only if the neighbor returns it; otherwise it
                pulls its own point, at a quarter of the weight. The pull is constant up to
                8% of the layout's extent and falls off beyond. Ignored with an optimizer.
            mutual_helper_factor (int): Neighbors searched to tell whether an edge is
                returned, in multiples of nn.
            shared_neighbors (Optional[int]): Weight each neighbor edge by the Jaccard
                overlap of both points' nearest neighbors, this many each plus the point
                itself; None turns it off.
            metric (str): Distance metric for KNN. On sparse X the exact search supports
                euclidean, manhattan and cosine; nndescent adds others, such as jaccard.
            n_jobs (int): Threads for the neighbour search and the CPU kernel; -1 uses all
                cores (the performance cores for the kernel on Apple silicon).
            config (Optional[FVHDConfig]): Configuration object.
            schedule (str): Step size over time: 'linear', 'cosine', 'constant' or 'autoadapt'.
            init (str | np.ndarray): 'pca', 'random' or an array of shape (N, n_components).
            random_state (int | RandomState | None): Seed; None follows the global torch seed.
            rn_resample_every (int): Epochs between new random neighbors; 0 keeps them fixed.
                Ignored with an optimizer, which always keeps them fixed.
            kernel (str): Force law along the edges: 'stress' or the heavy-tailed 'cauchy'.
            rn_targets (str): Target distance of random pairs: 'distance' scales their
                distance in X to a mean of 1, 'unit' uses 1. Ignored with kernel='cauchy'.
            compile (Optional[bool]): Run a compiled step: the Numba kernel on the CPU, and
                a Metal or CUDA kernel on the GPU, or torch.compile where the GPU has no kernel.
                None decides by the device and the size of the fit.
                Ignored with an optimizer.
            knn_backend (str): Neighbour search: 'exact', 'nndescent' (approximate, needs
                pynndescent) or 'auto', which picks nndescent above 100,000 points, or
                30,000 sparse ones.
            memory (str | joblib.Memory | None): Where to cache the neighbour search.
            rn_target_exponent (float): Raise the distance targets to this power before
                scaling them to a mean of 1; above 1 far pairs end up further apart.
                Only with rn_targets='distance'.
            rank_decay (Optional[float]): Weight the edge to the r-th nearest neighbor by
                r^-rank_decay, scaled to a mean of 1, so the nearest pull hardest. It acts
                mostly in the late phase, multiplies the shared_neighbors weights and
                expects nn_idx in order of distance. None weights the edges alike.
            spread (Optional[float]): In the late phase, push points down the gradient of
                the layout's density on a grid, with this strength, so the clusters keep
                their area. Only with n_components=2; None turns it off.
        """
        self.n_components = n_components
        self.nn = nn
        self.rn = rn
        self.c = c
        self.optimizer = optimizer
        self.optimizer_kwargs = optimizer_kwargs
        self.epochs = epochs
        self.eta = eta
        self.device = device
        self.autoadapt = autoadapt
        self.schedule = schedule
        self.init = init
        self.random_state = random_state
        self.rn_resample_every = rn_resample_every
        self.kernel = kernel
        self.rn_targets = rn_targets
        self.compile = compile
        self.knn_backend = knn_backend
        self.memory = memory
        self.rn_target_exponent = rn_target_exponent
        self.rank_decay = rank_decay
        self.spread = spread
        self.velocity_limit = velocity_limit
        self.verbose = verbose
        self.mutual_neighbors_epochs = mutual_neighbors_epochs
        self.mutual_helper_factor = mutual_helper_factor
        self.shared_neighbors = shared_neighbors
        self.metric = metric
        self.n_jobs = n_jobs
        self.config = config
        if isinstance(config, FVHDConfig):
            self._expand_config(config)

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.input_tags.sparse = True
        return tags

    def _expand_config(self, config: FVHDConfig) -> None:
        fields = FVHDConfig.model_fields
        changed = [
            name for name in fields if _is_changed(getattr(self, name), fields[name].default)
        ]
        if changed:
            raise ValueError(
                f"Pass either config or keyword arguments, not both: {', '.join(changed)}"
            )
        for name in fields:
            setattr(self, name, getattr(config, name))
        self.config = None

    def _validated_config(self) -> FVHDConfig:
        if self.config is not None:
            raise TypeError("config must be an FVHDConfig passed to the constructor")
        return FVHDConfig(**{name: getattr(self, name) for name in FVHDConfig.model_fields})

    def fit(self, X: Data, y=None, **kwargs):
        """
        Fit the model to X.

        Args:
            X: Input data, dense or SciPy sparse.
            y: Ignored.
            **kwargs: Additional arguments passed to fit_transform.

        Returns:
            self
        """
        self.fit_transform(X, y, **kwargs)
        return self

    def fit_transform(self, X: Data | None, y=None, **fit_params) -> np.ndarray:
        """
        Fit the model to X and return the transformed data.

        Args:
            X: Input data, dense or SciPy sparse. May be None when a neighbor graph is given,
                with init other than 'pca' and rn_targets='unit' or kernel='cauchy'.
            y: Ignored.
            **fit_params: Additional parameters including:
                - nn_idx (Optional[np.ndarray]): Precomputed nearest neighbor idxs.
                - rn_idx (Optional[np.ndarray]): Precomputed random neighbor idxs.
                - mutual_idx (Optional[np.ndarray]): Precomputed mn idxs.
                - nn_weights (Optional[np.ndarray]): Precomputed edge weights, one per nn idx.
                - graph (Optional[Graph]): Graph object containing nearest idxs.

        Returns:
            np.ndarray: The embedding.
        """
        nn_idx: np.ndarray | None = fit_params.get("nn_idx")
        rn_idx: np.ndarray | None = fit_params.get("rn_idx")
        mutual_idx: np.ndarray | None = fit_params.get("mutual_idx")
        nn_weights: np.ndarray | None = fit_params.get("nn_weights")
        graph = fit_params.get("graph")  # type: Graph | None
        if graph is not None and getattr(graph, "indexes", None) is not None:
            nn_idx = graph.indexes
        config = self._validated_config()
        X_np = self._validated_data(X, nn_idx, config)

        nn_idx, mutual_idx, nn_weights = self._compute_graphs(X_np, nn_idx, mutual_idx, nn_weights)
        init = self.init
        relabelling = Relabelling(nn_idx) if len(nn_idx) >= REORDER_AFTER else None
        if relabelling is not None:
            rows, graph = relabelling.rows, relabelling.graph
            X_np = None if X_np is None else rows(X_np)
            nn_idx = graph(nn_idx)
            mutual_idx = None if mutual_idx is None else graph(mutual_idx)
            nn_weights = None if nn_weights is None else rows(nn_weights)
            rn_idx = None if rn_idx is None else graph(rn_idx)
            if not isinstance(init, str) and len(init) == len(nn_idx):
                init = rows(init)

        engine = self._engine(config, X_np, nn_idx, mutual_idx, nn_weights, rn_idx, init)
        if self.optimizer is None:
            embedding = self._force_directed_method(engine)
        else:
            embedding = self._optimizer_method(engine)
        self.embedding_ = embedding if relabelling is None else relabelling.restore(embedding)
        return self.embedding_

    def _engine(
        self,
        config: FVHDConfig,
        X: np.ndarray | None,
        nn_idx: np.ndarray,
        mutual_idx: np.ndarray | None,
        nn_weights: np.ndarray | None,
        rn_idx: np.ndarray | None,
        init: Init | np.ndarray,
    ) -> Engine:
        generator = _torch_generator(self.random_state)
        n_points = len(nn_idx)
        compile = False if self.optimizer is not None else self.compile
        point_epochs = n_points * self.epochs
        self.device_ = pick_device(self.device, point_epochs, compile, self.n_components)
        backend = make_backend(self.device_, compile, point_epochs, self.n_jobs, self.n_components)
        positions = initial_positions(X, init, self.n_components, self.device_, generator, n_points)
        late_start = self._late_start()
        late_idx = mutual_idx if late_start is not None else None
        max_speed = self._max_velocity if self.velocity_limit else None
        return Engine(
            backend,
            positions,
            self._device_graph(nn_idx, late_idx, nn_weights, backend),
            self._partner_sampler(config, X, rn_idx, n_points, backend, generator),
            config.resolved_c,
            config.kernel,
            Motion(self._a, self._b, max_speed, self._vel_dump, self._push_memory, self._one_way),
            self._step_sizes(config.schedule),
            self.eta,
            late_start,
            self._density_field(n_points, late_start, backend),
        )

    def _density_field(
        self, n_points: int, late_start: int | None, backend: AnyBackend
    ) -> DensityField | None:
        if not self.spread or late_start is None or self.n_components != 2:
            return None
        kernel = isinstance(backend, NativeBackend | KernelBackend)
        return DensityField(self.spread, n_points, self._spread_every, kernel)

    def _validated_data(self, X: Data | None, nn_idx: np.ndarray | None, config: FVHDConfig) -> Any:
        if X is None:
            if nn_idx is None:
                raise ValueError("X is required unless nn_idx or graph is given")
            if isinstance(self.init, str) and self.init == "pca":
                raise ValueError("init='pca' needs X; pass init='random' or an array")
            if config.graded_targets:
                raise ValueError("rn_targets='distance' needs X; pass rn_targets='unit'")
            return None
        X_np = X.cpu().numpy() if isinstance(X, torch.Tensor) else X
        return validate_data(
            self, X_np, accept_sparse="csr", dtype=[np.float64, np.float32], ensure_min_samples=2
        )

    def _late_start(self) -> int | None:
        if self.optimizer is not None or not self.mutual_neighbors_epochs:
            return None
        return self.epochs - self.mutual_neighbors_epochs

    def _step_sizes(self, schedule: Schedule):
        if schedule == "autoadapt":
            return None
        factor = STEP_FACTORS[schedule]
        return lambda epoch: self.eta * factor(epoch / self.epochs)

    def _device_graph(
        self,
        nn_idx: np.ndarray,
        late_idx: np.ndarray | None,
        nn_weights: np.ndarray | None,
        backend: AnyBackend,
    ) -> DeviceGraph:
        """In the late phase a mutual edge pulls both its ends, and an edge the neighbour
        does not return pulls only its own point, so that no point is cut off from its
        neighbours."""

        def columns(array: np.ndarray, dtype: torch.dtype) -> Tensor:
            rows = np.ascontiguousarray(array[:, : self.nn].T)
            return torch.as_tensor(rows).to(backend.device, dtype)

        weights = None if nn_weights is None else columns(nn_weights, torch.float32)
        if self.rank_decay is not None:
            ranks = torch.from_numpy(rank_weights(self.nn, self.rank_decay)[:, None])
            ranks = ranks.to(backend.device)
            weights = ranks if weights is None else weights * ranks / (weights * ranks).mean()
        graph = DeviceGraph(columns(nn_idx, backend.index_dtype), weights=weights)
        if late_idx is not None:
            late_idx = late_idx[:, : self.nn]
            nn_idx = nn_idx[:, : late_idx.shape[1]]
            mutual = late_idx != np.arange(len(late_idx))[:, None]
            graph.late_neighbors = columns(np.where(mutual, late_idx, nn_idx), backend.index_dtype)
            graph.reactions = columns(mutual, torch.bool)
        return graph

    def _partner_sampler(
        self,
        config: FVHDConfig,
        X: np.ndarray | None,
        rn_idx: np.ndarray | None,
        n_points: int,
        backend: AnyBackend,
        generator: torch.Generator | None,
    ) -> PartnerSampler | ShiftSampler:
        device, dtype = backend.device, backend.index_dtype
        every = 0 if self.optimizer is not None else self.rn_resample_every
        draws = device_generator(generator, device.type)
        if rn_idx is not None:
            partners = torch.as_tensor(np.ascontiguousarray(rn_idx[:, : self.rn].T)).long()
            return PartnerSampler.fixed(
                partners.to(device, dtype), self._targets(config, X, partners, device)
            )
        if not config.graded_targets:
            return ShiftSampler.random(n_points, self.rn, every, device, dtype, generator, draws)
        size = max(self._pool_size, self.rn) if every else self.rn
        partners = random_partners(n_points, size, generator=generator)
        targets = self._targets(config, X, partners, device)
        return PartnerSampler(partners.to(device, dtype), targets, self.rn, every, draws)

    def _targets(
        self, config: FVHDConfig, X: np.ndarray | None, partners: Tensor, device: torch.device
    ) -> Tensor:
        if not config.graded_targets or X is None:
            return torch.ones(partners.shape, device=device)
        source = X if issparse(X) else torch.from_numpy(X)
        distances = original_distances(source, partners.T, self.metric)
        exponent = config.rn_target_exponent
        return scaled_targets(distances, exponent).T.contiguous().to(device, torch.float32)

    def _compute_graphs(
        self,
        X: np.ndarray | None,
        nn_idx: np.ndarray | None = None,
        mutual_idx: np.ndarray | None = None,
        nn_weights: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        has_late_phase = self.optimizer is None and self.mutual_neighbors_epochs
        needs_helper = has_late_phase and mutual_idx is None
        shared = self.shared_neighbors if nn_weights is None else None
        wanted = max(
            self.nn, self.nn * self.mutual_helper_factor if needs_helper else 0, shared or 0
        )

        if nn_idx is None:
            if X is None:
                raise ValueError("X is required unless nn_idx or graph is given")
            k = max(self.nn, min(wanted, X.shape[0] - 1))
            neighbors = self._nearest_neighbors(X, k)
        else:
            neighbors = drop_self(nn_idx, max(self.nn, min(wanted, usable_neighbors(nn_idx))))

        nn_idx = neighbors[:, : self.nn]
        self._warn_if_disconnected(neighbors)
        if needs_helper:
            mutual_idx = keep_mutual(nn_idx, neighbors)
        if shared:
            nn_weights = shared_neighbor_weights(neighbors, self.nn, shared)
        return nn_idx, mutual_idx, nn_weights

    def _warn_if_disconnected(self, neighbors: np.ndarray) -> None:
        share = largest_component_share(neighbors[:, : self.nn])
        if share >= MIN_COMPONENT_SHARE:
            return
        connected_k = smallest_connected_k(neighbors, MIN_COMPONENT_SHARE)
        hint = f"nn={connected_k} connects at least" if connected_k else "a larger nn may connect"
        warnings.warn(
            f"With nn={self.nn}, the largest connected part of the neighbor graph holds only "
            f"{share:.1%} of the points, and separate parts are placed arbitrarily; "
            f"{hint} {MIN_COMPONENT_SHARE:.0%}",
            stacklevel=2,
        )

    def _nearest_neighbors(self, X: np.ndarray, k: int) -> np.ndarray:
        backend = resolve_backend(self.knn_backend, X.shape[0], self.metric, issparse(X))
        seeded = backend == "nndescent" and isinstance(self.random_state, int)
        search = check_memory(self.memory).cache(nearest_neighbors, ignore=["n_jobs"])
        seed = self.random_state if seeded else None
        return search(X, k, self.metric, backend, self.n_jobs, seed)[0]

    def _optimizer_method(self, engine: Engine) -> np.ndarray:
        if not isinstance(self.optimizer, type):
            raise ValueError("Optimizer should be a class type")
        x = engine.x.requires_grad_()
        optimizer = self.optimizer(params=[x], **(self.optimizer_kwargs or {}))
        neighbors = engine.graph.neighbors
        partners, targets = engine.sampler.current()
        weights = engine.graph.weights

        for epoch in range(self.epochs):
            optimizer.zero_grad()
            near, far = pair_distances(x, neighbors), pair_distances(x, partners)
            total = stress(near, far, engine.c, None, weights, engine.kernel, targets)
            (total / (2 * self.nn)).backward()
            optimizer.step()
            if epoch % LOG_EVERY == 0 or epoch == self.epochs - 1:
                loss = total.item() / len(x)
                if not np.isfinite(loss):
                    raise RuntimeError("The optimizer diverged, try a smaller learning rate")
                if self.verbose:
                    print(f"\r{epoch} loss: {loss:.4f}", end="")
                if loss < 1e-10:
                    break

        if self.verbose:
            print()
        return x.detach().cpu().numpy()

    def _force_directed_method(self, engine: Engine) -> np.ndarray:
        for epoch in range(self.epochs):
            if self.verbose and epoch % LOG_EVERY == 0:
                loss = engine.stress(epoch).item()
                print(f"\rEpoch {epoch}/{self.epochs} loss: {loss:.4f}", end="")
            engine.step(epoch)
        if self.verbose:
            print()
        return engine.x.cpu().numpy()
