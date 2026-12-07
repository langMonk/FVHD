import warnings

import torch
import torch.nn.functional as F
from torch import Tensor

from . import cuda, metal, native

BLUR_RADIUS = 3
MARGIN = BLUR_RADIUS + 1
EXTENT_QUANTILE = 0.001
QUANTILE_SAMPLE = 100_000
MIN_CELLS = 16
MAX_CELLS = 1024


def _slopes() -> Tensor:
    """Cross-correlation kernels of the x and y slopes of a Gaussian blur of one cell."""
    offsets = torch.arange(-BLUR_RADIUS, BLUR_RADIUS + 1.0)
    blur = torch.exp(-offsets.square() / 2)
    blur /= blur.sum()
    slope = offsets * blur
    return torch.stack([torch.outer(slope, blur), torch.outer(blur, slope)])[:, None]


SLOPES = _slopes()


def cells_for(n_points: int) -> int:
    """About one point per cell."""
    return min(max(round(n_points**0.5), MIN_CELLS), MAX_CELLS)


def bounds(x: Tensor) -> tuple[Tensor, Tensor]:
    """Per axis, the range of all but the outermost points, from a sample."""
    sample = x[:: max(1, len(x) // QUANTILE_SAMPLE)]
    levels = torch.tensor([EXTENT_QUANTILE, 1 - EXTENT_QUANTILE], device=x.device)
    low, high = torch.quantile(sample, levels.to(x.dtype), dim=0)
    return low, high


def cloud_in_cell(x: Tensor, frame: Tensor, size: int) -> tuple[Tensor, Tensor]:
    """Flat indices of the 4 grid nodes around each point, and their bilinear weights."""
    u = ((x - frame[:2]) * frame[2]).clamp(0, size - 1.001)
    base = u.floor()
    fx, fy = (u - base).unbind(1)
    corner = base[:, 0].long() * size + base[:, 1].long()
    index = torch.stack([corner, corner + size, corner + 1, corner + size + 1])
    weights = torch.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])
    return index, weights


def splat(x: Tensor, frame: Tensor, size: int, kernel: bool = False) -> Tensor:
    if kernel and x.device.type == "mps":
        return metal.splat(x, frame, size)
    if kernel and x.device.type == "cuda":
        return cuda.splat(x, frame, size)
    if kernel:
        return torch.from_numpy(native.splat(x.numpy(), frame.numpy(), size))
    index, weights = cloud_in_cell(x, frame, size)
    density = torch.zeros(size * size, device=x.device, dtype=x.dtype)
    return density.index_add_(0, index.reshape(-1), weights.reshape(-1))


def field_force(field: Tensor, frame: Tensor, x: Tensor) -> Tensor:
    index, weights = cloud_in_cell(x, frame, field.shape[-1])
    return (field.reshape(2, -1)[:, index] * weights).sum(1).T


class DensityField:
    """`strength` times the gradient of the blurred point density, per cell and relative
    to the mean count. The grid is fixed by the layout it first sees, and points outside
    it feel no force; the density is recomputed every `every` epochs, with the backend's
    own kernel, Numba, Metal or CUDA, if `kernel`."""

    def __init__(self, strength: float, n_points: int, every: int, kernel: bool = False) -> None:
        self.strength = strength
        self.kernel = kernel
        self.cells = cells_for(n_points)
        self.size = self.cells + 2 * MARGIN
        self.every = every
        self.frame: Tensor | None = None
        self.field: Tensor | None = None
        self.slopes: Tensor | None = None

    def update(self, x: Tensor, epoch: int) -> tuple[Tensor, Tensor]:
        frame = self.frame = self._frame(x) if self.frame is None else self.frame
        if self.field is None or epoch % self.every == 0:
            self.field = self._field(x, frame)
        return self.field, frame

    def _frame(self, x: Tensor) -> Tensor:
        low, high = bounds(x)
        per_unit = self.cells / (high - low).max().clamp(min=1e-12)
        return torch.cat([low - MARGIN / per_unit, per_unit[None]])

    def _field(self, x: Tensor, frame: Tensor) -> Tensor:
        size = self.size
        if self.slopes is None:
            scale = self.strength * self.cells**2 / len(x)
            self.slopes = (scale * SLOPES).to(x.device, x.dtype)
        try:
            density = splat(x, frame, size, self.kernel)
        except Exception as error:
            if not self.kernel:
                raise
            warnings.warn(f"The density kernel failed, running without it: {error}", stacklevel=2)
            self.kernel = False
            density = splat(x, frame, size)
        density = density.view(1, 1, size, size)
        return F.conv2d(density, self.slopes, padding=BLUR_RADIUS)[0]
