import warnings
from typing import Any

import numpy as np
import torch
from sklearn.base import BaseEstimator
from sklearn.neighbors import NearestNeighbors
from sklearn.utils import check_random_state
from sklearn.utils.validation import validate_data
from torch import Tensor
from torch.optim import Optimizer

from .config import FVHDConfig, RandomTargets, Schedule
from .initialization import Init, initial_positions
from .knn import (
    drop_self,
    keep_mutual,
    largest_component_share,
    shared_neighbor_weights,
    smallest_connected_k,
    usable_neighbors,
)
from .sampling import (
    PartnerPool,
    device_generator,
    original_distances,
    random_partners,
    scaled_targets,
)
from .schedules import STEP_FACTORS
from .stress import Kernel, stress

MIN_COMPONENT_SHARE = 0.9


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

    _buffer_len = 10
    _max_velocity = 1.0
    _vel_dump = 0.95
    _min_eta = 0.01
    _max_eta = 0.5
    _a = 0.9
    _b = 0.3

    _x: Tensor | None = None
    _delta_x: Tensor | None = None
    _curr_max_velo: Tensor | None = None
    _curr_max_velo_idx = 0
    _current_epoch = 0
    _step_size: float
    _schedule: Schedule
    _resample_every = 0
    _resample_generator: torch.Generator | None = None
    _nn_weights: Tensor | None = None
    _c: float
    _kernel: Kernel
    _pool: PartnerPool | None = None
    _pool_size = 32
    _rn_targets: Tensor | float = 1.0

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
            device (str): Computation device ('cpu', 'cuda', 'mps').
            autoadapt (Optional[bool]): Deprecated, use schedule.
            velocity_limit (bool): Enable velocity limiting.
            verbose (bool): Print progress messages.
            mutual_neighbors_epochs (Optional[int]): Length of the late phase.
                Ignored with an optimizer.
            mutual_helper_factor (int): Helper graph size, in multiples of nn.
            shared_neighbors (Optional[int]): Weight each neighbor edge by the Jaccard
                overlap of both points' nearest neighbors, this many each plus the point
                itself; None turns it off.
            metric (str): Distance metric for KNN.
            n_jobs (int): Parallel jobs for KNN search.
            config (Optional[FVHDConfig]): Configuration object.
            schedule (str): Step size over time: 'linear', 'cosine', 'constant' or 'autoadapt'.
            init (str | np.ndarray): 'pca', 'random' or an array of shape (N, n_components).
            random_state (int | RandomState | None): Seed; None follows the global torch seed.
            rn_resample_every (int): Epochs between new random neighbors; 0 keeps them fixed.
                Ignored with an optimizer, which always keeps them fixed.
            kernel (str): Force law along the edges: 'stress' or the heavy-tailed 'cauchy'.
            rn_targets (str): Target distance of random pairs: 'distance' scales their
                distance in X to a mean of 1, 'unit' uses 1. Ignored with kernel='cauchy'.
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

    def fit(self, X: np.ndarray | torch.Tensor, y=None, **kwargs):
        """
        Fit the model to X.

        Args:
            X: Input data.
            y: Ignored.
            **kwargs: Additional arguments passed to fit_transform.

        Returns:
            self
        """
        self.fit_transform(X, y, **kwargs)
        return self

    def fit_transform(self, X: np.ndarray | torch.Tensor, y=None, **fit_params) -> np.ndarray:
        """
        Fit the model to X and return the transformed data.

        Args:
            X: Input data.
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
        config = self._validated_config()
        self._schedule = config.schedule
        self._c = config.resolved_c
        self._kernel = config.kernel
        generator = _torch_generator(self.random_state)
        X_np = X.cpu().numpy() if isinstance(X, torch.Tensor) else X
        X_np = validate_data(self, X_np, dtype=[np.float64, np.float32], ensure_min_samples=2)

        if graph is not None:
            if hasattr(graph, "indexes") and graph.indexes is not None:
                nn_idx = graph.indexes

        nn_idx, mutual_idx, nn_weights = self._compute_graphs(X_np, nn_idx, mutual_idx, nn_weights)

        x_data = torch.tensor(X_np, dtype=torch.float32).to(self.device)
        self._n_samples = x_data.shape[0]
        self._nn_weights = (
            None
            if nn_weights is None
            else torch.tensor(
                nn_weights[:, : self.nn, None], dtype=torch.float32, device=self.device
            )
        )

        nn_tensor = torch.tensor(nn_idx.astype(np.int32)).to(self.device)

        if rn_idx is not None:
            rn_tensor = torch.tensor(rn_idx[:, : self.rn].astype(np.int32)).to(self.device)
            self._resample_every = 0
        else:
            rn_tensor = random_partners(self._n_samples, self.rn, generator=generator)
            rn_tensor = rn_tensor.to(self.device)
            self._resample_every = 0 if self.optimizer else self.rn_resample_every

        positions = initial_positions(X_np, self.init, self.n_components, self.device, generator)
        self._x = positions[:, None]
        self._resample_generator = device_generator(generator, self.device)
        self._delta_x = torch.zeros_like(self._x)

        self._pool = None
        self._rn_targets = 1.0
        if config.graded_targets and self._resample_every:
            self._pool = PartnerPool(
                x_data,
                self.metric,
                max(self._pool_size, self.rn),
                self.device,
                self._resample_generator,
            )
            rn_tensor, targets = self._pool.draw(self.rn, self._resample_generator)
            self._rn_targets = targets[..., None]
        elif config.graded_targets:
            targets = scaled_targets(original_distances(x_data, rn_tensor, self.metric))
            self._rn_targets = targets[..., None]

        nn_tensor_flat = nn_tensor.reshape(-1)
        rn_tensor_flat = rn_tensor.reshape(-1)
        if self.optimizer is None:
            self.embedding_ = self._force_directed_method(
                nn_tensor_flat, rn_tensor_flat, mutual_idx
            )
        else:
            self.embedding_ = self._optimizer_method(
                self._n_samples, nn_tensor_flat, rn_tensor_flat
            )

        return self.embedding_

    def _compute_graphs(
        self,
        X: np.ndarray,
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

        available = len(X) - 1 if nn_idx is None else usable_neighbors(nn_idx)
        k = max(self.nn, min(wanted, available))
        neighbors = self._nearest_neighbors(X, k) if nn_idx is None else drop_self(nn_idx, k)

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
        search = NearestNeighbors(n_neighbors=k, metric=self.metric, n_jobs=self.n_jobs)
        return search.fit(X).kneighbors(return_distance=False)

    def _resample(self, epoch: int, RN: Tensor) -> Tensor:
        if not self._resample_every or epoch == 0 or epoch % self._resample_every:
            return RN
        if self._pool is None:
            return random_partners(
                self._n_samples, self.rn, self.device, self._resample_generator
            ).reshape(-1)
        partners, targets = self._pool.draw(self.rn, self._resample_generator)
        self._rn_targets = targets[..., None]
        return partners.reshape(-1)

    def _stress(self, nn_dist: Tensor, rn_dist: Tensor, constant_pull: bool = False) -> Tensor:
        return stress(
            nn_dist,
            rn_dist,
            self._c,
            constant_pull,
            self._nn_weights,
            self._kernel,
            self._rn_targets,
        )

    def _optimizer_method(self, N, NN, RN):
        """Optimization using PyTorch optimizers."""
        assert self._x is not None, "self._x must be initialized"
        self._x.requires_grad_()

        if isinstance(self.optimizer, type):
            optimizer_instance = self.optimizer(params=[self._x], **(self.optimizer_kwargs or {}))
        else:
            raise ValueError("Optimizer should be a class type")

        for i in range(self.epochs):
            loss = self._optimizer_step(optimizer_instance, NN, RN)
            if not torch.isfinite(loss):
                raise RuntimeError("The optimizer diverged, try a smaller learning rate")
            if loss < 1e-10:
                return self._x[:, 0].detach().cpu().numpy()
            if self.verbose and i % 100 == 0:
                print(f"\r{i} loss: {loss.item():.4f}", end="")

        if self.verbose:
            print()

        return self._x[:, 0].detach().cpu().numpy()

    def _optimizer_step(self, optimizer, NN, RN) -> Tensor:
        optimizer.zero_grad()
        nn_diffs, nn_dist = self._calculate_distances(NN)
        rn_diffs, rn_dist = self._calculate_distances(RN)

        total = self._stress(nn_dist, rn_dist)
        (total / (2 * self.nn)).backward()
        optimizer.step()
        return total.detach() / self._n_samples

    def _calculate_distances(self, indices: torch.Tensor):
        assert self._x is not None, "self._x must be initialized"
        target_points = torch.index_select(self._x, 0, indices.long()).view(
            self._x.shape[0], -1, self.n_components
        )
        diffs = self._x - target_points
        dist = torch.linalg.vector_norm(diffs + 1e-8, dim=-1, keepdim=True)
        return diffs, dist

    def _force_directed_method(
        self, NN: Tensor, RN: Tensor, mutual_indexes: np.ndarray | None
    ) -> np.ndarray:
        """
        Force-directed graph layout optimization.

        This is the core custom implementation of the FVHD algorithm. It does not use
        autograd but manually computes forces and updates positions using a
        momentum-based update rule with velocity limiting and a step-size schedule.

        Args:
            NN (torch.Tensor): Flat nearest neighbor indices (N * nn).
            RN (torch.Tensor): Flat random neighbor indices (N * rn).
            mutual_indexes (Optional[np.ndarray]): Late-phase neighbor indices (N x nn).

        Returns:
            np.ndarray: The resulting embedding (N x n_components).
        """
        assert self._x is not None, "self._x must be initialized"
        NN = NN.long()
        late_NN = None
        if self.mutual_neighbors_epochs and mutual_indexes is not None:
            late_NN = torch.as_tensor(
                mutual_indexes[:, : self.nn].astype(np.int64), device=self.device
            ).reshape(-1)

        self._curr_max_velo = torch.zeros(self._buffer_len, device=self.device)
        self._curr_max_velo_idx = 0
        self._step_size = self.eta

        for i in range(self.epochs):
            self._current_epoch = i
            if self._schedule != "autoadapt":
                self._step_size = self.eta * STEP_FACTORS[self._schedule](i / self.epochs)

            RN = self._resample(i, RN).long()
            neighbors = late_NN if late_NN is not None and self._in_late_phase() else NN
            nn_dist, rn_dist = self.__force_directed_step(neighbors, RN)

            if self.verbose and i % 100 == 0:
                loss = self._stress(nn_dist, rn_dist, self._in_late_phase()) / self._n_samples
                print(f"\rEpoch {i}/{self.epochs} loss: {loss.item():.4f}", end="")

        if self.verbose:
            print()

        return self._x[:, 0].cpu().numpy()

    def __force_directed_step(self, NN: Tensor, RN: Tensor) -> tuple[Tensor, Tensor]:
        """
        Perform a single step of force-directed optimization.

        Returns:
             tuple[Tensor, Tensor]: The neighbor and random-pair distances before the step.
        """
        nn_diffs, nn_dist = self._calculate_distances(NN)
        rn_diffs, rn_dist = self._calculate_distances(RN)

        f_nn, f_rn = self.__compute_forces(rn_dist, nn_diffs, rn_diffs, nn_dist, NN, RN)

        assert self._delta_x is not None, "self._delta_x must be initialized"
        assert self._x is not None, "self._x must be initialized"
        self._delta_x.mul_(self._a).sub_(f_nn, alpha=self._b).sub_(f_rn, alpha=self._b * self._c)
        speed = torch.linalg.vector_norm(self._delta_x, dim=-1)

        if self.velocity_limit:
            scale = (self._max_velocity / (speed + 1e-8)).clamp_(max=1.0)
            self._delta_x *= scale[..., None]

        self._x.add_(self._delta_x, alpha=self._step_size)

        if self._schedule == "autoadapt":
            self._auto_adaptation(speed)

        if self.velocity_limit:
            self._delta_x *= self._vel_dump

        return nn_dist, rn_dist

    def _auto_adaptation(self, sqrt_velocity):
        """
        Automatically adapt learning rate (eta) based on system energy (velocity).
        """
        assert self._delta_x is not None, "self._delta_x must be initialized"
        assert self._curr_max_velo is not None, "self._curr_max_velo must be initialized"
        v_rms = self._delta_x.square().sum(dim=-1).mean().sqrt()
        self._curr_max_velo[self._curr_max_velo_idx] = sqrt_velocity.max()
        self._curr_max_velo_idx = (self._curr_max_velo_idx + 1) % self._buffer_len
        v_max = self._curr_max_velo.mean()

        if self._in_late_phase() or v_max > 10 * v_rms:
            self._step_size /= 1.01
        elif v_max < 10 * v_rms:
            self._step_size *= 1.01

        self._step_size = min(max(self._step_size, self._min_eta), self._max_eta)

    def _in_late_phase(self) -> bool:
        if not self.mutual_neighbors_epochs:
            return False
        return self.epochs - self._current_epoch <= self.mutual_neighbors_epochs

    def __compute_forces(self, rn_dist, nn_diffs, rn_diffs, nn_dist, NN, RN):
        """
        Compute total forces acting on each point.
        """
        if self._in_late_phase():
            f_nn = nn_diffs / (nn_dist + 1e-8)
        elif self._kernel == "cauchy":
            f_nn = 2 / (2 + nn_dist.square()) * nn_diffs
        else:
            f_nn = nn_diffs
        if self._nn_weights is not None:
            f_nn = self._nn_weights * f_nn

        if self._kernel == "cauchy":
            squared = rn_dist.square()
            f_rn = -2 / ((1 + squared) * (2 + squared)) * rn_diffs
        else:
            f_rn = (rn_dist - self._rn_targets) / (rn_dist + 1e-8) * rn_diffs

        return self._net_force(f_nn, NN), self._net_force(f_rn, RN)

    def _net_force(self, pair_forces: Tensor, partners: Tensor) -> Tensor:
        return pair_forces.sum(dim=1, keepdim=True) - self._reactions(pair_forces, partners)

    def _reactions(self, pair_forces: Tensor, partners: Tensor) -> Tensor:
        if pair_forces.device.type == "cpu":
            rows = partners.view(self._n_samples, -1, 1).expand_as(pair_forces)
            per_column = torch.zeros_like(pair_forces).scatter_add_(0, rows, pair_forces)
            return per_column.sum(dim=1, keepdim=True)
        flat = pair_forces.reshape(-1, self.n_components)
        return torch.zeros_like(pair_forces[:, 0]).index_add_(0, partners, flat)[:, None]
