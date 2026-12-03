import warnings
from typing import Any

import numpy as np
import torch
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.neighbors import NearestNeighbors
from torch import Tensor
from torch.optim import Optimizer

from knn import (
    drop_self,
    keep_mutual,
    largest_component_share,
    smallest_connected_k,
    usable_neighbors,
)

from .config import FVHDConfig, Schedule
from .initialization import Init, initial_positions
from .schedules import STEP_FACTORS

MIN_COMPONENT_SHARE = 0.9


class FVHD(BaseEstimator, TransformerMixin):
    """
    Fast Visualization of High-Dimensional Data (FVHD).

    Implements a force-directed graph layout algorithm for dimensionality reduction.
    """

    def __init__(
        self,
        n_components: int = 2,
        nn: int = 8,
        rn: int = 2,
        c: float = 0.1,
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
        metric: str = "euclidean",
        n_jobs: int = -1,
        config: FVHDConfig | None = None,
        schedule: Schedule = "linear",
        init: Init | np.ndarray = "pca",
    ) -> None:
        """
        Initialize FVHD.

        Args:
            n_components (int): Target dimensionality.
            nn (int): Number of nearest neighbors.
            rn (int): Number of random neighbors.
            c (float): Attraction/Repulsion balance coefficient.
            optimizer (Optional[Type[Optimizer]]): PyTorch optimizer class.
            optimizer_kwargs (Dict[str, Any]): Arguments for the optimizer.
            epochs (int): Number of optimization epochs.
            eta (float): Initial learning rate.
            device (str): Computation device ('cpu', 'cuda', 'mps').
            autoadapt (Optional[bool]): Deprecated, use schedule.
            velocity_limit (bool): Enable velocity limiting.
            verbose (bool): Print progress messages.
            mutual_neighbors_epochs (Optional[int])
            mutual_helper_factor (int): Helper graph size, in multiples of nn.
            metric (str): Distance metric for KNN.
            n_jobs (int): Parallel jobs for KNN search.
            config (Optional[FVHDConfig]): Configuration object.
            schedule (str): Step size over time: 'linear', 'cosine', 'constant' or 'autoadapt'.
            init (str | np.ndarray): 'pca', 'random' or an array of shape (N, n_components).
        """
        if config:
            self.config = config
        else:
            self.config = FVHDConfig(
                n_components=n_components,
                nn=nn,
                rn=rn,
                c=c,
                optimizer=optimizer,
                optimizer_kwargs=optimizer_kwargs,
                epochs=epochs,
                eta=eta,
                device=device,
                autoadapt=autoadapt,
                velocity_limit=velocity_limit,
                verbose=verbose,
                mutual_neighbors_epochs=mutual_neighbors_epochs,
                mutual_helper_factor=mutual_helper_factor,
                metric=metric,
                n_jobs=n_jobs,
                schedule=schedule,
                init=init,
            )

        self.n_components = self.config.n_components
        self.nn = self.config.nn
        self.rn = self.config.rn
        self.c = self.config.c
        self.optimizer = self.config.optimizer
        self.optimizer_kwargs = self.config.optimizer_kwargs
        self.epochs = self.config.epochs
        self.eta = self.config.eta
        self.device = self.config.device
        self.autoadapt = self.config.autoadapt
        self.schedule = self.config.schedule
        self.init = self.config.init
        self.velocity_limit = self.config.velocity_limit
        self.verbose = self.config.verbose
        self.mutual_neighbors_epochs = self.config.mutual_neighbors_epochs
        self.mutual_helper_factor = self.config.mutual_helper_factor
        self.metric = self.config.metric
        self.n_jobs = self.config.n_jobs

        self.embedding_ = None
        self._x = None
        self._delta_x = None
        self._current_epoch = 0
        self._buffer_len = 10
        self._curr_max_velo = None
        self._curr_max_velo_idx = 0
        self._max_velocity = 1.0
        self._vel_dump = 0.95
        self._step_size = self.eta
        self._min_eta = 0.01
        self._max_eta = 0.5
        self._a = 0.9
        self._b = 0.3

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
                - graph (Optional[Graph]): Graph object containing nearest idxs.

        Returns:
            np.ndarray: The embedding.
        """
        nn_idx: np.ndarray | None = fit_params.get("nn_idx")
        rn_idx: np.ndarray | None = fit_params.get("rn_idx")
        mutual_idx: np.ndarray | None = fit_params.get("mutual_idx")
        graph = fit_params.get("graph")  # type: Graph | None
        if isinstance(X, torch.Tensor):
            X_np = X.cpu().numpy()
        else:
            X_np = X

        if graph is not None:
            if hasattr(graph, "indexes") and graph.indexes is not None:
                nn_idx = graph.indexes

        nn_idx, mutual_idx = self._compute_graphs(X_np, nn_idx, mutual_idx)

        x_data = torch.tensor(X_np, dtype=torch.float32).to(self.device)
        self._n_samples = x_data.shape[0]

        nn_tensor = torch.tensor(nn_idx.astype(np.int32)).to(self.device)

        if rn_idx is not None:
            rn_tensor = torch.tensor(rn_idx[:, : self.rn].astype(np.int32)).to(self.device)
        else:
            rn_tensor = torch.randint(0, self._n_samples, (self._n_samples, self.rn)).to(
                self.device
            )

        nn_tensor_flat = nn_tensor.reshape(-1)
        rn_tensor_flat = rn_tensor.reshape(-1)

        self._x = initial_positions(X_np, self.init, self.n_components, self.device)[:, None]
        self._delta_x = torch.zeros_like(self._x)

        if self.optimizer is None:
            # Ensure mutual_idx is not None for type checker
            mutual_idx_safe = mutual_idx if mutual_idx is not None else np.array([], dtype=np.int64)
            self.embedding_ = self._force_directed_method(
                x_data, nn_tensor_flat, rn_tensor_flat, mutual_idx_safe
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
    ) -> tuple[np.ndarray, np.ndarray | None]:
        has_late_phase = self.optimizer is None and self.mutual_neighbors_epochs
        needs_helper = has_late_phase and mutual_idx is None
        wanted = self.nn * self.mutual_helper_factor if needs_helper else self.nn

        available = len(X) - 1 if nn_idx is None else usable_neighbors(nn_idx)
        k = max(self.nn, min(wanted, available))
        neighbors = self._nearest_neighbors(X, k) if nn_idx is None else drop_self(nn_idx, k)

        nn_idx = neighbors[:, : self.nn]
        self._warn_if_disconnected(neighbors)
        if needs_helper:
            mutual_idx = keep_mutual(nn_idx, neighbors)
        return nn_idx, mutual_idx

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

        loss = torch.mean(nn_dist * nn_dist) + self.c * torch.mean((1 - rn_dist) * (1 - rn_dist))
        loss.backward()
        optimizer.step()
        return loss

    def _calculate_distances(self, indices: torch.Tensor):
        assert self._x is not None, "self._x must be initialized"
        target_points = torch.index_select(self._x, 0, indices.long()).view(
            self._x.shape[0], -1, self.n_components
        )
        diffs = self._x - target_points
        dist = torch.sqrt(torch.sum((diffs + 1e-8) * (diffs + 1e-8), dim=-1, keepdim=True))
        return diffs, dist

    def _force_directed_method(
        self,
        X_tensor: torch.Tensor,
        NN: torch.Tensor,
        RN: torch.Tensor,
        mutual_indexes: np.ndarray,
    ) -> np.ndarray:
        """
        Force-directed graph layout optimization.

        This is the core custom implementation of the FVHD algorithm. It does not use
        autograd but manually computes forces and updates positions using a
        momentum-based update rule with velocity limiting and auto-adaptive
        learning rate.

        Args:
            X_tensor (torch.Tensor): Input data tensor (N x D).
            NN (torch.Tensor): Nearest neighbor indices (N x k).
            RN (torch.Tensor): Random neighbor indices (N x r).
            mutual_indexes (np.ndarray): Indices of mutual nearest neighbors.

        Returns:
            np.ndarray: The resulting embedding (N x n_components).
        """
        nn_new = NN.reshape(X_tensor.shape[0], self.nn, 1)
        nn_new = (
            nn_new.expand(-1, -1, self.n_components).reshape(-1, self.n_components).to(torch.long)
        )

        rn_new = RN.reshape(X_tensor.shape[0], self.rn, 1)
        rn_new = (
            rn_new.expand(-1, -1, self.n_components).reshape(-1, self.n_components).to(torch.long)
        )

        assert self._x is not None, "self._x must be initialized"

        self._curr_max_velo = torch.zeros(self._buffer_len, device=self.device)
        self._step_size = self.eta

        for i in range(self.epochs):
            self._current_epoch = i
            if self.schedule != "autoadapt":
                self._step_size = self.eta * STEP_FACTORS[self.schedule](i / self.epochs)

            current_NN = NN
            current_NN_new = nn_new

            if self._in_late_phase():
                mutual_nn = (
                    torch.tensor(mutual_indexes[:, : self.nn].astype(np.int32))
                    .to(self.device)
                    .reshape(-1)
                )
                current_NN = mutual_nn
                current_NN_new = current_NN.reshape(X_tensor.shape[0], self.nn, 1)
                current_NN_new = current_NN_new.expand(-1, -1, self.n_components).reshape(
                    -1, self.n_components
                )
                current_NN_new = current_NN_new.to(torch.long)

            loss = self.__force_directed_step(current_NN, RN, current_NN_new, rn_new)

            if self.verbose and i % 100 == 0:
                print(f"\rEpoch {i}/{self.epochs} loss: {loss.item():.4f}", end="")

        if self.verbose:
            print()

        return self._x[:, 0].cpu().numpy()

    def __force_directed_step(self, NN, RN, NN_new, RN_new):
        """
        Perform a single step of force-directed optimization.

        Returns:
             Tensor: The scalar loss value for this step.
        """
        nn_diffs, nn_dist = self._calculate_distances(NN)
        rn_diffs, rn_dist = self._calculate_distances(RN)

        f_nn, f_rn = self.__compute_forces(rn_dist, nn_diffs, rn_diffs, nn_dist, NN_new, RN_new)

        f = -f_nn - self.c * f_rn
        assert self._delta_x is not None, "self._delta_x must be initialized"
        self._delta_x = self._a * self._delta_x + self._b * f

        squared_velocity = torch.sum(self._delta_x * self._delta_x, dim=-1)
        sqrt_velocity = torch.sqrt(squared_velocity)

        if self.velocity_limit:
            mask = squared_velocity > self._max_velocity**2
            if mask.any():
                scale = self._max_velocity / (sqrt_velocity[mask] + 1e-8)
                self._delta_x[mask] *= scale.reshape(-1, 1)

        self._x += self._step_size * self._delta_x

        if self.schedule == "autoadapt":
            self._auto_adaptation(sqrt_velocity)

        if self.velocity_limit:
            self._delta_x *= self._vel_dump

        loss = torch.mean(nn_dist**2) + self.c * torch.mean((1 - rn_dist) ** 2)
        return loss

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

    def __compute_forces(self, rn_dist, nn_diffs, rn_diffs, nn_dist, NN_new, RN_new):
        """
        Compute total forces acting on each point.
        """
        if self._in_late_phase():
            nn_attraction = 1.0 / (nn_dist + 1e-8)
            f_nn = nn_attraction * nn_diffs
        else:
            f_nn = nn_diffs

        f_rn = (rn_dist - 1) / (rn_dist + 1e-8) * rn_diffs

        NN_new_3d = NN_new.view(self._n_samples, -1, self.n_components)
        RN_new_3d = RN_new.view(self._n_samples, -1, self.n_components)

        minus_f_nn = torch.zeros_like(f_nn).scatter_add_(0, NN_new_3d, f_nn)
        minus_f_rn = torch.zeros_like(f_rn).scatter_add_(0, RN_new_3d, f_rn)

        f_nn -= minus_f_nn
        f_rn -= minus_f_rn
        f_nn = torch.sum(f_nn, dim=1, keepdim=True)
        f_rn = torch.sum(f_rn, dim=1, keepdim=True)
        return f_nn, f_rn
