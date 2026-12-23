import json
import re
from pathlib import Path

import pytest

import admesh3d

ROOT = Path(__file__).parents[1]


def test_version_below_one_and_matches_pyproject():
    text = (Path(__file__).parents[1] / "pyproject.toml").read_text()
    pv = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M).group(1)
    assert admesh3d.__version__ == pv
    assert int(pv.split(".")[0]) < 1


@pytest.mark.parametrize("name, pattern", [
    ("CITATION.cff", r'^version:\s*"?([^"\s]+)"?\s*$'),
    ("README.md", r"^\s*version\s*=\s*\{([^}]+)\}"),
], ids=["CITATION.cff", "README.md"])
def test_version_agrees_in_metadata_files(name, pattern):
    text = (ROOT / name).read_text(encoding="utf-8")
    assert re.findall(pattern, text, re.MULTILINE) == [admesh3d.__version__]


def test_version_agrees_in_zenodo_json():
    metadata = json.loads((ROOT / ".zenodo.json").read_text(encoding="utf-8"))
    assert metadata["version"] == admesh3d.__version__
