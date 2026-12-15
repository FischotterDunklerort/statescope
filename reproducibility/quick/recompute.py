"""Independent recounts using the distributed supplementary records."""
from collections import Counter
import csv
import json
from statistics import median, quantiles


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def coverage(root):
    folder = root / "evidence/input"
    records = rows(folder / "historical_path_results.csv")
    baseline = rows(folder / "matched_baseline_results.csv")
    votes = {(v["query_id"], v["rule"]): (v["decision"], v["ground_truth"]) for v in baseline}
    rules = ("whole", "field", "direct", "full")
    labels = ("PASS", "VIOLATION", "UNKNOWN")
    if len(votes) != len(baseline) or len(votes) != 5 * len(records):
        raise ValueError("Duplicate or incomplete rule votes")
    if len({r["query_id"] for r in records}) != len(records):
        raise ValueError("Duplicate query")
    for r in records:
        if r["full"] != r["explicit"]:
            raise ValueError("Graph mismatch for " + r["query_id"])
        for rule in (*rules, "explicit"):
            if votes[r["query_id"], rule] != (r[rule], r["ground_truth"]) or r[rule] not in labels:
                raise ValueError("Invalid vote for " + r["query_id"])
    final = [r for r in records if r["evidence_condition"] == "A_complete" and r["purpose"] == "prediction"]
    if len(final) != 196 or len({r["history"] for r in final}) != 196 or len(records) != 2092:
        raise ValueError("Unexpected study population")
    result = {}
    for name, group in (("final", final), ("all", records)):
        result[name] = {}
        for rule in rules:
            counts = Counter(r[rule] for r in group)
            result[name][rule] = [counts[label] for label in labels]
    return result, {"decisions": labels, "matched_votes": len(votes), "graph_matches": len(records)}


def memory(root):
    path = root / "6.4_cost/linux/runs.jsonl"
    data = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    index = {(r["dataset"], r["mode"], r["block"]): r for r in data}
    if len(index) != 90 or len(data) != 90:
        raise ValueError("Expected 90 distinct processes")
    result = {}
    for dataset in ("co2", "elec_equip"):
        result[dataset] = {}
        for mode in ("native", "full", "registered_only"):
            peaks, changes, ratios = [], [], []
            for block in range(15):
                run = index[dataset, mode, block]
                base = index[dataset, "native", block]
                if run["scores"] != base["scores"] or len(run["scores"]) != 10:
                    raise ValueError("Unmatched fold scores")
                if mode != "native" and run["decisions"] != ["PASS"] * 5 + ["VIOLATION"] * 5:
                    raise ValueError("Unexpected decisions")
                peak, ref = run["peak_KiB"], base["peak_KiB"]
                peaks.append(peak / 1024)
                changes.append((peak - ref) / 1024)
                ratios.append(peak / ref)
            low, middle, high = quantiles(peaks, n=4, method="inclusive")
            result[dataset][mode] = [round(middle, 2), round(high-low, 2),
                                     round(median(changes), 2), round(median(ratios), 3)]
    return result, {"processes": len(index), "columns": ["median MiB", "IQR MiB", "paired MiB", "paired ratio"]}
