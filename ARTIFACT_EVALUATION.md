# Evaluating StateScope

Start with the [installation guide](REPRODUCIBILITY.md). Run commands from the extracted source root. The wheel supplies the Python modules. The source archive also contains the examples, tests and quick runner.

| Check | Evidence of success | Scope |
|---|---|---|
| python -m statescope --version | StateScope 0.1.4 | Installed release |
| python examples/listing_1.py | VIOLATION PASS UNKNOWN PASS | Retention, replacement, missing record and recovery |
| [Quick cases](reproducibility/quick/README.md) | Four passing cases in core mode | Selected synthetic operations |
| Quick cases with the supplement | Six passing cases | Adds Tables 7 and 14 from saved observations |
| [Time series](reproducibility/timeseries/README.md) | 96 correct and 12 unresolved at the cutoff, 588 correct and 60 unresolved overall | Training and evaluation for Table 11 |

A passing test means the expected decision was reproduced. A decision can be UNKNOWN when a necessary observation is unavailable. The [experiment index](reproducibility/evidence/PAPER_TO_ARTIFACT_MAP.md) describes the scope of each comparison.
