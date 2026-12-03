import warnings
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .initialization import Init

Schedule = Literal["linear", "cosine", "constant", "autoadapt"]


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
    c: float = Field(default=0.1, description="Attraction/Repulsion balance coefficient.")
    epochs: int = Field(default=2000, description="Number of optimization epochs.")
    eta: float = Field(default=0.2, description="Initial learning rate / Step size.")
    schedule: Schedule = Field(default="linear", description="How the step size changes.")
    init: Init | np.ndarray = Field(
        default="pca", description="Initial embedding: pca, random or an array."
    )
    random_state: int | np.random.RandomState | None = Field(
        default=None, description="Seed for the start and the random neighbors."
    )
    device: str = Field(default="cpu", description="Computing device (cpu, cuda, mps).")
    autoadapt: bool | None = Field(default=None, description="Deprecated, use schedule.")
    velocity_limit: bool = Field(default=True, description="Enable velocity limiting.")
    verbose: bool = Field(default=True, description="Enable verbose output.")
    mutual_neighbors_epochs: int | None = Field(
        default=300, description="Epochs to use mutual neighbors graph."
    )
    mutual_helper_factor: int = Field(
        default=4, description="Helper graph size for the mutual filter, in multiples of nn."
    )
    shared_neighbors: int | None = Field(
        default=None,
        ge=1,
        description="Weight each neighbor edge by the overlap of this many nearest neighbors.",
    )
    metric: str = Field(default="euclidean", description="Distance metric for KNN.")
    n_jobs: int = Field(default=-1, description="Number of parallel jobs for KNN.")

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

    @model_validator(mode="after")
    def _shared_neighbors_cover_the_edges(self) -> "FVHDConfig":
        if self.shared_neighbors is not None and self.shared_neighbors < self.nn:
            raise ValueError(f"shared_neighbors must be at least nn={self.nn}")
        return self
