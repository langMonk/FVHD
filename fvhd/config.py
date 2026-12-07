import warnings
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .initialization import Init
from .knn import KnnBackend
from .sampling import TARGET_METRICS
from .stress import Kernel

Schedule = Literal["linear", "cosine", "constant", "autoadapt"]
RandomTargets = Literal["distance", "unit"]
CAUCHY_C = 30.0
GRADED_C = 2.0
UNIT_C = 0.1


class FVHDConfig(BaseModel):
    """
    Configuration for FVHD algorithm.
    """

    n_components: int = Field(default=2, description="Number of dimensions for the embedding.")
    nn: int = Field(default=8, description="Number of nearest neighbors.")
    rn: int = Field(default=2, description="Number of random neighbors.")
    rn_resample_every: int = Field(
        default=1, ge=0, description="Epochs between new random neighbors, 0 keeps them fixed."
    )
    c: float | None = Field(
        default=None, description="Weight of the random pairs; None picks one for the mode."
    )
    kernel: Kernel = Field(default="stress", description="Force law: stress or cauchy.")
    rn_targets: RandomTargets = Field(
        default="distance", description="Target distance of random pairs: distance or unit."
    )
    rn_target_exponent: float = Field(
        default=1.5, gt=0, description="Power of the distance targets before scaling to mean 1."
    )
    compile: bool | None = Field(
        default=None,
        description="Run a compiled step (Numba, Metal, CUDA or torch.compile); None decides.",
    )
    epochs: int = Field(default=2000, description="Number of optimization epochs.")
    eta: float = Field(default=0.2, description="Initial learning rate / Step size.")
    schedule: Schedule = Field(default="linear", description="How the step size changes.")
    init: Init | np.ndarray = Field(
        default="pca", description="Initial embedding: pca, random or an array."
    )
    random_state: int | np.random.RandomState | None = Field(
        default=None, description="Seed for the start and the random neighbors."
    )
    device: str = Field(default="cpu", description="Computing device (cpu, cuda, mps or auto).")
    autoadapt: bool | None = Field(default=None, description="Deprecated, use schedule.")
    velocity_limit: bool = Field(default=True, description="Enable velocity limiting.")
    verbose: bool = Field(default=True, description="Enable verbose output.")
    mutual_neighbors_epochs: int | None = Field(
        default=300, description="Length of the late phase, which favours mutual neighbors."
    )
    mutual_helper_factor: int = Field(
        default=4, description="Neighbors searched to tell mutual edges, in multiples of nn."
    )
    shared_neighbors: int | None = Field(
        default=None,
        ge=1,
        description="Weight each neighbor edge by the overlap of this many nearest neighbors.",
    )
    rank_decay: float | None = Field(
        default=None,
        ge=0,
        description="Weight the edge to the r-th neighbor by r^-rank_decay, scaled to mean 1.",
    )
    spread: float | None = Field(
        default=0.5,
        ge=0,
        description="Push points out of crowded places in the late phase, in 2 dimensions.",
    )
    metric: str = Field(default="euclidean", description="Distance metric for KNN.")
    n_jobs: int = Field(default=-1, description="Number of parallel jobs for KNN.")
    knn_backend: KnnBackend = Field(
        default="auto", description="Neighbour search: exact, nndescent or auto."
    )
    memory: Any = Field(default=None, description="Directory or joblib.Memory for the search.")

    optimizer: Any | None = Field(
        default=None, description="Optimizer class (e.g. torch.optim.Adam)."
    )
    optimizer_kwargs: dict[str, Any] | None = Field(
        default=None, description="Keyword arguments for the optimizer."
    )

    model_config = ConfigDict(arbitrary_types_allowed=True)

    @model_validator(mode="after")
    def _resolve_deprecated_autoadapt(self) -> "FVHDConfig":
        if self.autoadapt is not None:
            self.schedule = "autoadapt" if self.autoadapt else "constant"
            self.autoadapt = None
            warnings.warn(
                f"autoadapt is deprecated and overrides schedule; use schedule={self.schedule!r}",
                FutureWarning,
                stacklevel=2,
            )
        return self

    @property
    def resolved_c(self) -> float:
        if self.c is not None:
            return self.c
        if self.kernel == "cauchy":
            return CAUCHY_C
        return GRADED_C if self.graded_targets and self.optimizer is None else UNIT_C

    @property
    def graded_targets(self) -> bool:
        return self.kernel == "stress" and self.rn_targets == "distance"

    @model_validator(mode="after")
    def _target_distances_need_a_known_metric(self) -> "FVHDConfig":
        if self.graded_targets and self.metric not in TARGET_METRICS:
            raise ValueError(
                f"rn_targets='distance' supports the metrics {', '.join(TARGET_METRICS)}; "
                f"use rn_targets='unit' with metric={self.metric!r}"
            )
        return self

    @model_validator(mode="after")
    def _shared_neighbors_cover_the_edges(self) -> "FVHDConfig":
        if self.shared_neighbors is not None and self.shared_neighbors < self.nn:
            raise ValueError(f"shared_neighbors must be at least nn={self.nn}")
        return self
