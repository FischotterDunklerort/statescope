# StateScope

StateScope v0.1.4 audits whether excluded rows participated in the construction of a fitted scikit-learn model. An update on permitted rows can still use coefficients, transformed features, or trees learned earlier. StateScope observes reviewed operations and checks whether that evidence applies to the model selected for prediction or continued training.

A verified, disjoint source upper bound supports `PASS`. A verified excluded dependency supports `VIOLATION`. Insufficient evidence leads to `UNKNOWN`. These decisions depend on authentic row identities and source declarations, accurate operation contracts, and a valid association with the current model.

## Install and run

Use Python 3.13.9 in an isolated environment. On Windows, run the following commands from this directory.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r reproducibility/requirements-quick.txt .
.\.venv\Scripts\python.exe reproducibility/quick/run.py
.\.venv\Scripts\python.exe reproducibility/quick/verify.py
```

The default command re-executes four synthetic cases, including [Listing 1](examples/listing_1.py). It uses the installed package and has no evidence-archive dependency. The [offline installation instructions](REPRODUCIBILITY.md) explain how to prepare a local wheelhouse. The [artifact evaluation guide](ARTIFACT_EVALUATION.md) explains what each check establishes.

## Time-series audit reproduction

Install `python -m pip install ".[timeseries]"` in the isolated environment, then run:

```text
python -m statescope.reproduce_timeseries --output timeseries-audit.json
```

The same module is available in the release wheel. The procedure trains models on the
public Mauna Loa CO₂ and Eurostat monthly manufacturing turnover series distributed with
statsmodels. It runs time-series cross-validation and compares cache reuse, retained trees,
and checkpoint recovery in forecasting backtests with controlled leakage. See the
[workflow guide](reproducibility/timeseries/README.md) for pinned dependencies, controls,
expected decisions, and the standalone wheel command.

## Research evidence

[Supported operations](docs/supported_operations.md) and [limitations](docs/limitations.md) describe the reviewed profiles. The [experiment index](reproducibility/evidence/PAPER_TO_ARTIFACT_MAP.md) links the paper to code and supplementary records. To recount Tables 7 and 14, extract the companion supplement and run the following from the repository root, using a fresh output directory.

```text
python -m statescope --version
python reproducibility/quick/run.py --archive ../StateScope_Supplementary_Material --output study-check
python reproducibility/quick/verify.py study-check
```

The supplement contains selected study records. Its own verify.py covers additional comparisons. See the [reproduction guide](REPRODUCIBILITY.md) for scope and prerequisites.

## Citation and license

Cite StateScope v0.1.4 using [CITATION.cff](CITATION.cff). SIQI LI licenses the StateScope software under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) for the copyright notice. Third-party data, raw records, and derived evidence have separate permissions.
