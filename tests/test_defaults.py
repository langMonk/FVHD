import inspect

import pytest

from fvhd import FVHD
from fvhd.config import FVHDConfig

ESTIMATOR_DEFAULTS = {
    name: parameter.default
    for name, parameter in inspect.signature(FVHD.__init__).parameters.items()
    if name not in ("self", "config")
}


def test_estimator_and_config_have_the_same_parameters():
    assert set(ESTIMATOR_DEFAULTS) == set(FVHDConfig.model_fields)


@pytest.mark.parametrize("name", FVHDConfig.model_fields)
def test_default_agrees_between_estimator_and_config(name):
    assert ESTIMATOR_DEFAULTS[name] == FVHDConfig.model_fields[name].default
