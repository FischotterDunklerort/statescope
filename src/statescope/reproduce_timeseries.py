"""Reproduce the temporal provenance audit on two public forecasting series.

Run with python -m statescope.reproduce_timeseries.
"""

import argparse
import json
import pickle
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
from dmcasrc.autofact.persistence import encoded_chunks
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import SGDRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import Audit, ProvenanceStore, __version__


class MemoryPath:
    """Read stored bytes without relying on a machine-specific filesystem path."""

    def __init__(self, records, name=""):
        self.records = records
        self.name = name

    def __truediv__(self, name):
        return MemoryPath(self.records, name)

    def read_bytes(self):
        return self.records[self.name]

    def read_text(self):
        return self.read_bytes().decode()


class MemoryProvenanceStore(ProvenanceStore):
    """Use production checkpoint encoding with an in-process storage backend."""

    def __init__(self):
        self.storage_format = "json"
        self.root = MemoryPath({})
        self.native_records = []

    def _atomic(self, path, blob):
        path.records[path.name] = bytes(blob)

    def _atomic_json(self, path, val):
        self._atomic(path, b"".join(encoded_chunks(val)))


def make_sgd():
    return SGDRegressor(
        max_iter=10, tol=None, random_state=316, learning_rate="constant", eta0=0.02
    )


def make_forest():
    return RandomForestRegressor(
        n_estimators=4,
        max_depth=4,
        bootstrap=False,
        n_jobs=1,
        warm_start=True,
        random_state=316,
    )


@dataclass(frozen=True)
class Data:
    X: object
    y: object
    ids: tuple


def series(loader, origin, past, future):
    d = loader.load_pandas().data
    values = d.iloc[:, 0].to_numpy(dtype=np.float64)
    dates = tuple(t.date().isoformat() for t in d.index)
    lags = (1, 2, 3, 4)
    idx = np.arange(4, len(values))
    h = idx[:, None] - lags
    ok = np.isfinite(values[h]).all(axis=1) & np.isfinite(values[idx])
    idx = idx[ok]
    h = h[ok]
    # Unfitted change representation. Current target and all four input readings are sources.
    raw = values[h]
    xx = np.diff(raw[:, ::-1], axis=1) / 10
    yy = values[idx] - raw[:, 0]
    ids = tuple(dates[i] for i in idx)
    raw_parents = {dates[j]: {dates[j], *(dates[k] for k in v)} for j, v in zip(idx, h)}

    def segment(lo, hi):
        ix = np.flatnonzero((idx >= lo) & (idx < hi))
        assert len(ix) >= 6
        return Data(xx[ix], yy[ix], tuple(ids[j] for j in ix))

    data = {
        "A": segment(origin - 2 * past, origin - past),
        "B": segment(origin - past, origin),
        "F": segment(origin + 4, origin + 4 + future),
        "H": segment(origin + 8 + future, origin + 8 + 2 * future),
        "P": segment(origin + 4, origin + 8 + 2 * future),
    }
    policies = {
        "time": set(dates[origin:]),
        "recent": set(dates[origin - past : origin]),
        "past": set(dates[origin - 2 * past : origin - past - 4]),
        "future": set(dates[origin + 4 : origin + 4 + future]),
        "late": set(dates[origin + 8 + future :]),
        "before": set(dates[: origin - 2 * past - 4]),
    }
    # Passing query IDs only; no model consumes an assessment array.
    assessment_ids = {
        name: tuple(key for key in ids if raw_parents[key] & s)
        for name, s in policies.items()
    }
    assert not (set(data["A"].ids) | set(data["B"].ids)) & set(assessment_ids["time"])
    assert set(data["F"].ids) <= set(assessment_ids["time"])
    assert set(data["H"].ids) <= set(assessment_ids["time"])
    print(
        "window",
        loader.__name__,
        dates[origin],
        *[len(data[k].ids) for k in ("A", "B", "F", "H")],
        len(idx),
    )
    return data, policies, assessment_ids, raw_parents, dates[origin]


# Explicit version graph built during a separate native run.
class DependencyGraph:
    def __init__(self):
        self.nodes = {}

    def add(self, label, k=None, parents=(), complete=True):
        assert label not in self.nodes and all(p in self.nodes for p in parents)
        self.nodes[label] = (k, parents, complete)
        return label

    def query(self, selected, blocked, batches):
        seen = set()
        rows = set()
        closed = True
        todo = [selected]
        while todo:
            j = todo.pop()
            if j in seen:
                continue
            seen.add(j)
            k, parents, complete = self.nodes[j]
            closed = closed and complete
            if k is not None:
                rows.update(batches[k].ids)
            todo.extend(parents)
        return (
            "VIOLATION"
            if not rows.isdisjoint(blocked)
            else "PASS"
            if closed
            else "UNKNOWN"
        )


def build_reference_graph(case, batches):
    g = DependencyGraph()

    def fit(m, k, tag, parents=(), continue_fit=False, x=None, closed=True):
        b = batches[k]
        (m.partial_fit if continue_fit else m.fit)(b.X if x is None else x, b.y)
        return m, g.add(tag, k, parents, closed)

    def more(m, k, prev):
        return fit(m, k, "selected", (prev,), True)

    if case == "fresh":
        m, root = fit(make_sgd(), "B", "selected")
    elif case == "clean_resume":
        m, old = fit(make_sgd(), "A", "initial")
        m, root = more(m, "B", old)
    elif case.startswith("cache"):
        sc, producer = fit(StandardScaler(), "F", "first_scaler")
        buf = sc.transform(batches["B"].X)
        cache = g.add("initial_cache", "B", (producer,))
        if case == "cache_replace":
            sc, producer = fit(sc, "A", "rebuilt_scaler")
            buf = sc.transform(batches["B"].X)
            cache = g.add("rebuilt_cache", "B", (producer,))
        m, root = fit(make_sgd(), "B", "selected", (cache,), x=buf)
    elif case.startswith("trees"):
        forest, old = fit(make_forest(), "F", "initial")
        before = {id(tree): tree for tree in forest.estimators_}
        forest.n_estimators = 8
        forest.warm_start = case == "trees_future"
        m, _ = fit(forest, "B", "latest")
        dep = (
            ("latest", old)
            if any(before.get(id(tree)) is tree for tree in m.estimators_)
            else ("latest",)
        )
        root = g.add("selected", parents=dep)
    else:
        k = "A" if case.endswith("clean") else "F"
        obj, old = fit(make_sgd(), k, "original")
        obj = pickle.loads(pickle.dumps(obj, protocol=5))
        tracked = case != "checkpoint_plain"
        checkpoint = g.add("load", parents=(old,) if tracked else (), complete=tracked)
        m, root = more(obj, "B", checkpoint)
    return g, root


LABELS = (
    "fresh",
    "clean_resume",
    "cache_future",
    "cache_replace",
    "trees_future",
    "trees_reset",
    "checkpoint_bound",
    "checkpoint_plain",
    "checkpoint_clean",
)


def native_key(m, features):
    if isinstance(m, SGDRegressor):
        return (
            m.predict(features).tobytes(),
            m.coef_.tobytes(),
            m.intercept_.tobytes(),
            m.t_,
        )
    return (
        m.predict(features).tobytes(),
        tuple(
            (
                t.tree_.feature.tobytes(),
                t.tree_.threshold.tobytes(),
                t.tree_.value.tobytes(),
            )
            for t in m.estimators_
        ),
    )


def branch(case, batches, a=None):
    def train(m, k, continue_fit=False, x=None):
        row = batches[k]
        entry = row.X if x is None else x
        return (m.partial_fit if continue_fit else m.fit)(entry, row.y)

    ref = None
    direct = None
    historical = set()
    transform = None
    if case == "fresh":
        m = train(make_sgd(), "B")
        direct = "B"
        ref = ("B",)
        historical = {"B"}
    if case == "clean_resume":
        m = train(train(make_sgd(), "A"), "B", True)
        direct = "B"
        ref = ("A", "B")
        historical = set(ref)
    if case in ("cache_future", "cache_replace"):
        scaler = StandardScaler().fit(batches["F"].X)
        cached_features = scaler.transform(batches["B"].X)
        if case == "cache_replace":
            scaler.fit(batches["A"].X)
            cached_features = scaler.transform(batches["B"].X)
        m = train(make_sgd(), "B", x=cached_features)
        direct = "B"
        transform = scaler
        ref = ("B", "F" if case == "cache_future" else "A")
        historical = {"B", "F"} | set(ref)
        # Audit cache source against producer's fit event and consumed object.
        if a:
            cap = a.capture
            link = cap._witness_features[id(cached_features)]
            assert (
                link[0] is cached_features
                and link[1] == cap._state_events[id(scaler)].event_id
            )
            assert tuple(cap._known_members(cached_features)) == batches["B"].ids
    if case in ("trees_future", "trees_reset"):
        m = train(make_forest(), "F")
        old = tuple(m.estimators_)
        m.n_estimators = 8
        m.warm_start = case == "trees_future"
        train(m, "B")
        reused = set(old) & set(m.estimators_)
        assert len(reused) == 4 if m.warm_start else not reused
        ref = ("B", "F") if reused else ("B",)
        direct = "B"
        historical = {"B", "F"}
    if case.startswith("checkpoint"):
        key = "A" if case.endswith("clean") else "F"
        m = train(make_sgd(), key)
        if not a:
            m = pickle.loads(pickle.dumps(m, protocol=5))
        else:
            raise AssertionError("checkpoint must have separate capture")
        train(m, "B", True)
        ref = (key, "B")
        direct = "B"
        historical = set(ref)
    return m, ref, direct, historical, transform


def report_case(
    a,
    m,
    case,
    native,
    sets,
    batches,
    policies,
    assessment_ids,
    raw_parents,
    bins,
    cutoff,
    match,
    applied,
    graph,
    root,
):
    m_ref, used, direct, historical, transform = native
    probe = batches["P"].X
    original = transform.transform(probe) if transform is not None else probe
    projected = applied.transform(probe) if applied is not None else probe
    assert np.array_equal(original, projected)
    assert native_key(m, projected) == native_key(m_ref, original), case
    # Expected results use raw observations, independently of audit assessment IDs.
    raw = set.union(*(raw_parents[i] for k in used for i in batches[k].ids))

    def has(labels, name):
        return any(i in sets[name] for k in labels for i in batches[k].ids)

    for name, dates in policies.items():
        truth = "VIOLATION" if raw & dates else "PASS"
        if name == "time":
            match[truth] += 1
        # Same-evidence recorder trusts exact bound source dependencies as present.
        equal = graph.query(root, sets[name], batches)
        assert equal in ("UNKNOWN", truth)

        def ordinary(k, policy_name=name):
            return "VIOLATION" if has(k, policy_name) else "PASS"

        query = np.empty((len(assessment_ids[name]), 1), dtype=float)
        assert len(assessment_ids[name]) > 0
        a.bind_members(query, list(assessment_ids[name]), source="trusted_raw")
        result = a.check(m, assessment=query, purpose="prediction")
        got = result["decision"]
        assert got == equal, (case, cutoff, name, truth, got, equal)
        for method, answer in [
            ("state", got),
            ("direct", ordinary((direct,))),
            ("history", ordinary(historical)),
            ("graph", equal),
        ]:
            for subset in (name, "ALL"):
                b = bins[case, subset, method]
                b["n"] += 1
                b["unknown"] += answer == "UNKNOWN"
                b["error"] += answer not in ("UNKNOWN", truth)
                b["correct"] += answer == truth
        if name == "time" and case.startswith("trees"):
            ev = a.capture._state_events[id(m)]
            assert ev.attributes["state_dependency_gaps"] == []
    prediction = m.predict(
        applied.transform(batches["H"].X) if applied is not None else batches["H"].X
    )
    assert np.isfinite(prediction).all()
    return float(mean_absolute_error(batches["H"].y, prediction))


def audit_window(loader, origin, past, future, bins, maes):
    batches, policies, assessment_ids, parents, date = series(
        loader, origin, past, future
    )
    masks = {k: frozenset(v) for k, v in assessment_ids.items()}
    matched = Counter()

    def bind(a):
        for b in batches.values():
            a.bind_members(b.X, list(b.ids), source="trusted_raw")

    for case in LABELS:
        native = branch(case, batches)
        graph, root = build_reference_graph(case, batches)
        if case.startswith("checkpoint"):
            key = "A" if case.endswith("clean") else "F"
            store = MemoryProvenanceStore()
            with Audit(boundary="observed fits") as first:
                bind(first)
                base = make_sgd().fit(batches[key].X, batches[key].y)
                ident = store.save(first.capture, base)
                raw = store.root.records[ident + ".bin"]
            with Audit(boundary="observed fits") as a:
                bind(a)
                m = (
                    pickle.loads(raw)
                    if case.endswith("plain")
                    else store.load(a.capture, ident)
                )
                m.partial_fit(batches["B"].X, batches["B"].y)
                mae = report_case(
                    a,
                    m,
                    case,
                    native,
                    masks,
                    batches,
                    policies,
                    assessment_ids,
                    parents,
                    bins,
                    date,
                    matched,
                    None,
                    graph,
                    root,
                )
        else:
            with Audit(boundary="observed fits") as a:
                bind(a)
                m, _, _, _, scaler = branch(case, batches, a)
                mae = report_case(
                    a,
                    m,
                    case,
                    native,
                    masks,
                    batches,
                    policies,
                    assessment_ids,
                    parents,
                    bins,
                    date,
                    matched,
                    scaler,
                    graph,
                    root,
                )
        maes[loader.__name__, case].append(mae)
    print("temporal_truth", loader.__name__, date, dict(matched))


def compare_backtests(protocol):
    bins = defaultdict(Counter)
    maes = defaultdict(list)
    for ld, origins, past, future in protocol:
        for t in origins:
            audit_window(ld, t, past, future, bins, maes)
    for (label, policy, method), v in bins.items():
        if policy in ("time", "ALL"):
            print(
                "score",
                label,
                policy,
                method,
                *[v[k] for k in ("n", "correct", "unknown", "error")],
            )
    for key, v in maes.items():
        print("mae", *key, len(v), round(statistics.median(v), 5))
    return {
        "counts": [
            dict(case=case, policy=policy, method=method, **counts)
            for (case, policy, method), counts in bins.items()
        ],
        "median_mae": [
            {
                "dataset": dataset,
                "case": case,
                "windows": len(values),
                "mae": statistics.median(values),
            }
            for (dataset, case), values in maes.items()
        ],
    }


def compare_cross_validation(datasets):
    results = []
    for loader, block in datasets:
        df = loader.load_pandas().data
        v = df.iloc[:, 0].to_numpy(dtype=np.float64)
        dates = tuple(str(x.date()) for x in df.index)
        raw = np.arange(4, len(v))
        ix = np.array([j for j in raw if np.all(np.isfinite(v[j - 4 : j + 1]))])
        xx = np.diff(v[ix[:, None] - np.array([4, 3, 2, 1])], axis=1) / 10
        yy = v[ix] - v[ix - 1]
        ids = tuple(dates[j] for j in ix)
        pairs = list(TimeSeriesSplit(n_splits=5, test_size=block, gap=4).split(xx))

        def plain(forecast, features, targets=yy, splits=pairs):
            return cross_validate(
                forecast,
                features,
                targets,
                cv=splits,
                scoring="neg_mean_absolute_error",
                n_jobs=1,
                error_score="raise",
                return_estimator=True,
                return_indices=True,
            )

        for mode in ("pipeline", "before_split"):
            if mode == "pipeline":
                p = plain(make_pipeline(StandardScaler(), make_sgd()), xx)
            else:
                p = plain(make_sgd(), StandardScaler().fit_transform(xx))
            matches = []
            with Audit(boundary="observed fits") as a:
                a.bind_members(xx, list(ids), source="trusted_raw")
                if mode == "pipeline":
                    got = plain(make_pipeline(StandardScaler(), make_sgd()), xx)
                else:
                    trans = StandardScaler().fit_transform(xx)
                    got = plain(make_sgd(), trans)
                assert np.array_equal(p["test_score"], got["test_score"])
                for j, (m, tr, te) in enumerate(
                    zip(
                        got["estimator"],
                        got["indices"]["train"],
                        got["indices"]["test"],
                    )
                ):
                    assert np.array_equal(tr, pairs[j][0]) and np.array_equal(
                        te, pairs[j][1]
                    )
                    cut = ix[te[0]] - 4
                    # Keep all raw observations used by the test targets and the preceding lags excluded.
                    assert ix[tr[-1]] < cut
                    bad = [ids[i] for i, k in enumerate(ix) if k >= cut]
                    q = np.zeros((len(bad), 1))
                    a.bind_members(q, bad, source="trusted_raw")
                    actual = a.check(m, assessment=q, purpose="prediction")["decision"]
                    matches.append(actual)
                    assert actual == ("PASS" if mode == "pipeline" else "VIOLATION"), (
                        loader.__name__,
                        mode,
                        j,
                        actual,
                    )
            print(
                "native_cv",
                loader.__name__,
                mode,
                len(matches),
                dict(Counter(matches)),
                "mae",
                round(float(-np.mean(got["test_score"])), 5),
            )
            results.append(
                {
                    "dataset": loader.__name__,
                    "mode": mode,
                    "decisions": matches,
                    "mean_mae": float(-np.mean(got["test_score"])),
                }
            )
    return results


def main(argv=None):
    """Run the experiments against the installed StateScope package."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("all", "backtest", "cv"), default="all")
    parser.add_argument("--output", type=Path, help="Write a new JSON summary file.")
    args = parser.parse_args(argv)
    if args.output is not None and args.output.exists():
        parser.error("--output must name a new file.")
    if not __debug__:
        parser.error("Run without -O so that the experimental checks stay enabled.")
    try:
        from statsmodels.datasets import co2, elec_equip
    except ModuleNotFoundError as error:
        if error.name != "statsmodels":
            raise
        parser.error(
            "Install the timeseries extra or the pinned time-series requirements."
        )
    versions = {"statescope": __version__}
    for package in ("scikit-learn", "numpy", "scipy", "pandas", "statsmodels"):
        versions[package] = version(package)
    if versions["scikit-learn"] != "1.8.0" or versions["statsmodels"] != "0.14.5":
        parser.error(
            "This experiment requires scikit-learn 1.8.0 and statsmodels 0.14.5."
        )
    print("versions", versions)
    summary = {"versions": versions}
    with threadpool_limits(limits=1):
        if args.suite in ("backtest", "all"):
            summary["backtest"] = compare_backtests(
                [
                    (co2, [870, 1120, 1370, 1620, 1870, 2120], 96, 24),
                    (elec_equip, [86, 112, 138, 164, 190, 216], 36, 12),
                ]
            )
        if args.suite in ("cv", "all"):
            summary["cross_validation"] = compare_cross_validation(
                ((co2, 52), (elec_equip, 12))
            )
    if args.output is not None:
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(summary, output, indent=2, allow_nan=False)
            output.write("\n")


if __name__ == "__main__":
    main()
