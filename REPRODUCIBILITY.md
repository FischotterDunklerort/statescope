# Reproducibility

## Install

Use Python 3.13.9 with the [pinned reviewer dependencies](reproducibility/requirements-quick.txt). Install from this source directory with `python -m pip install -r reproducibility/requirements-quick.txt .` in a fresh virtual environment. For an offline installation, obtain the platform-compatible dependency wheels in advance and use the reviewed wheel.

```text
python -m pip download --only-binary=:all: -r reproducibility/requirements-quick.txt -d wheelhouse
python -m pip install --no-index --find-links wheelhouse -r reproducibility/requirements-quick.txt PATH_TO_REVIEWED_WHEEL
python -m pip check
```

The first command prepares the wheelhouse and can run on a network-enabled machine. Building the source offline also requires setuptools 77.0.3 or later and wheel. The validation uses setuptools 80.9.0 and wheel 0.45.1.

## Check the installed software

```text
python -m statescope --version
python examples/listing_1.py
python reproducibility/quick/run.py
python reproducibility/quick/verify.py
```

The default output directory is quick-output. For repeat runs choose a fresh directory with --output and pass it to verify.py. With pytest installed, run python -m pytest -q tests from the source root.

## Check the study

Extract StateScope_Supplementary_Material.zip into a sibling directory named StateScope_Supplementary_Material. The path after --archive must contain evidence/ and 6.4_cost/.

```text
python reproducibility/quick/run.py --archive ../StateScope_Supplementary_Material --output study-check
python reproducibility/quick/verify.py study-check
```

Run python verify.py in the supplement root for its broader offline checks. To train the forecasting models follow the [time-series guide](reproducibility/timeseries/README.md). For graph fixtures see the [optional replay guide](reproducibility/full/run_instructions.md). Consult the [experiment index](reproducibility/evidence/PAPER_TO_ARTIFACT_MAP.md) before comparing performance across environments.
