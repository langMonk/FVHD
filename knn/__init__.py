import warnings

from fvhd.knn import *  # noqa: F403
from fvhd.knn import __all__ as __all__

warnings.warn("knn has moved to fvhd.knn", DeprecationWarning, stacklevel=2)
