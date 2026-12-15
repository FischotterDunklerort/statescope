# Time-series audit reproduction

This evaluation uses the StateScope 0.1.4 release. The runner is installed in the
wheel as `statescope.reproduce_timeseries` and is also present in the source tree.

## Installation

Use an isolated Python environment. The packaged reproduction was checked on
Linux with Python 3.12.16. The original research run used Windows and Python
3.13.9. Commands below assume the environment's Python is active.

From the extracted source directory, build and install the package with the
[version-pinned requirements](../requirements-timeseries.txt).

```text
python -m pip install -r reproducibility/requirements-timeseries.txt .
python -m pip check
python -m statescope.reproduce_timeseries --output timeseries-audit.json
```

To validate the wheel, run the following from the directory containing the wheel.
Set `SOURCE_DIRECTORY` to the extracted source directory or provide its absolute path.

```text
python -m pip install -r SOURCE_DIRECTORY/reproducibility/requirements-timeseries.txt statescope-0.1.4-py3-none-any.whl
python -m pip check
python -m statescope.reproduce_timeseries --output timeseries-audit.json
```

For a wheel-only installation, use
`python -m pip install "statescope-0.1.4-py3-none-any.whl[timeseries]"`.
This resolves the experiment dependencies without the source directory. Use the
pinned requirements above to match the validated numerical environment exactly.
For offline execution, install the supplied StateScope wheel and dependency wheels
previously downloaded for the target platform. Once installed, the runner uses local data.

`--suite cv` runs only the cross-validation check. `--suite backtest` runs only the
backtests. With no `--output` argument the runner prints metrics to standard output.
An output path must be new. The JSON records library versions, individual case totals
for all policies, and mean or median absolute error. A failed reference comparison
terminates with a nonzero exit code. The runner requires Python assertions.

## Data and protocol

The datasets are provided by statsmodels 0.14.5. `co2` holds weekly Mauna Loa
atmospheric CO₂ measurements. `elec_equip` holds the Eurostat monthly
working-day-adjusted turnover index for the euro-area manufacturing series documented
in that dataset module. There are 2,284 and 257 dated observations, respectively.
Keeping only finite target and lag observations leaves 2,139 and 253 supervised rows.
The experiments use three lagged differences to predict the next observation's
change. The dataset loaders operate offline.

- **Cross-validation.** Five chronological folds per dataset with a four-row gap.
  Compare fitting the scaler inside each fold against fitting it on all rows before
  the split. Verify the gap in the original time index and compare audited and native
  scores.
- **Backtests.** Six cutoff dates per dataset, nine model paths per cutoff, and six
  exclusion policies per model. Compare using the last batch, using all historical
  batches, traversing an explicit graph given the dependency facts, and querying
  StateScope. Verify the row sources, retained tree identities, and native
  predictions. Controlled paths exercise cache reuse, warm-start trees, and checkpoint
  reload, as well as replacement and clean controls.

For the primary cutoff policy, future observations are those at or after the cutoff.
The runner maps original observation dates to each supervised row's target and lag
dates. The audit unit is a supervised row. The checkpoint test uses StateScope's
real serialization and validation code with an in-process byte store and fresh audit
contexts. Its scope is same-process recovery.

## Expected checks

The cross-validation check produces 10 isolated folds with fold-local scaling
and 10 violations with global scaling. The primary cutoff policy yields the following
counts across 108 queries. Fold and policy queries share some datasets and interventions.

| Method | Correct | Unknown | Incorrect |
|---|---:|---:|---:|
| Last batch | 60 | 0 | 48 |
| All historical batches | 84 | 0 | 24 |
| Explicit dependency graph | 96 | 12 | 0 |
| StateScope | 96 | 12 | 0 |

All 12 StateScope abstentions occur when only the checkpoint model is loaded.
The same model loaded with provenance yields 12 confirmed violations. Across all
six policies StateScope reports 588 correct, 60 unknown and zero incorrect decisions
in 648 queries, with the same decisions as the graph. These counts describe controlled
paths on real data. MAE documents numerical behavior and has no role in classifying
leakage. Compare forecasts within the same software environment.

