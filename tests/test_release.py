"""Public version consistency for installed releases and source checkouts."""
from importlib.metadata import PackageNotFoundError, version
import subprocess
import sys
import tomllib
from pathlib import Path

import statescope
from dmcasrc.adapters.ultralytics_yolo.adapter import UltralyticsYoloAdapter


def test_release_version():
    root = Path(__file__).resolve().parents[1]
    expected = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf8"))["project"]["version"]
    assert statescope.__version__ == expected
    assert UltralyticsYoloAdapter().version() == expected
    try:
        installed = version("statescope")
    except PackageNotFoundError:
        assert Path(statescope.__file__).resolve().is_relative_to(root / "src")
    else:
        assert installed == expected
    for module in ("statescope", "dmcasrc.cli.main"):
        result = subprocess.check_output([sys.executable, "-m", module, "--version"], text=True)
        assert result.strip() == "StateScope " + expected
