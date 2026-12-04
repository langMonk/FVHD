import re
from pathlib import Path

import pytest

import fvhd.knn
from fvhd.config import FVHDConfig

PARAMETERS = (Path(__file__).parent.parent / "wiki" / "Parameters.md").read_text()
DOCUMENTED_DEFAULTS = re.findall(
    r"^- `(\w+)`:.*?\(default: `?(None|[\d.]+\d|\d)\b", PARAMETERS, re.M
)


def test_old_knn_package_still_works_and_warns():
    with pytest.warns(DeprecationWarning, match="fvhd.knn"):
        import knn

    assert all(getattr(knn, name) is getattr(fvhd.knn, name) for name in fvhd.knn.__all__)


def test_parameters_page_documents_defaults():
    assert len(DOCUMENTED_DEFAULTS) >= 8


@pytest.mark.parametrize(("name", "stated"), DOCUMENTED_DEFAULTS)
def test_documented_defaults_match_the_config(name, stated):
    assert stated == str(FVHDConfig.model_fields[name].default)
