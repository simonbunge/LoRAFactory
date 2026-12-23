"""Analysis over retained benchmark observations, with explicit pairing and units."""

from __future__ import annotations

from collections import defaultdict
from math import isfinite, sqrt
from statistics import mean, stdev

from .benchmark import comparison

ACTIONS = {"analysis_comparison": "read"}

# Two-sided 95% Student t critical values for degrees of freedom 1..30.
_T95 = [
    12.706,
    4.303,
    3.182,
    2.776,
    2.571,
    2.447,
    2.365,
    2.306,
    2.262,
    2.228,
    2.201,
    2.179,
    2.160,
    2.145,
    2.131,
    2.120,
    2.110,
    2.101,
    2.093,
    2.086,
    2.080,
    2.074,
    2.069,
    2.064,
    2.060,
    2.056,
    2.052,
    2.048,
    2.045,
    2.042,
]


def percentile(values, p):
    """Linear interpolation between order statistics (Hyndman-Fan type 7)."""
    ordered = sorted(float(v) for v in values if v is not None and isfinite(float(v)))
    if not ordered:
        return None
    position = (len(ordered) - 1) * p
    low = int(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (position - low) * (ordered[high] - ordered[low])


def uncertainty(values):
    values = [float(v) for v in values if v is not None and isfinite(float(v))]
    n = len(values)
    result = {
        "method": "two-sided 95% Student t interval over paired differences",
        "n": n,
        "mean": mean(values) if n else None,
        "low": None,
        "high": None,
    }
    if n >= 2:
        df = n - 1
        if df <= 30:
            critical = _T95[df - 1]
        else:
            z = 1.959963984540054
            critical = (
                z
                + (z**3 + z) / (4 * df)
                + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
                + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3)
            )
        margin = critical * stdev(values) / sqrt(n)
        result.update(low=result["mean"] - margin, high=result["mean"] + margin)
    return result


def _matches(fact, filters, mode, exclude):
    for field, selected in filters.items():
        if not isinstance(selected, list):
            raise ValueError("Filter selections must be lists")
        if not selected:
            continue
        value = fact.get(field)
        if isinstance(value, list):
            membership = [item in value for item in selected]
            if not (
                all(membership) if mode.get(field, "any") == "all" else any(membership)
            ):
                return False
        elif value not in selected:
            return False
    for field, selected in exclude.items():
        if not isinstance(selected, list):
            raise ValueError("Filter exclusions must be lists")
        value = fact.get(field)
        if (
            any(item in value for item in selected)
            if isinstance(value, list)
            else value in selected
        ):
            return False
    return True


def _key(fact):
    return (
        fact["condition_id"],
        fact["repetition"],
        fact["seed"],
        fact.get("metric_revision", 1),
    )


def _pairs(facts, controls, label):
    index = defaultdict(list)
    for control in controls:
        if control.get("eligible") and control.get("value") is not None:
            index[_key(control)].append(control)
    paired, excluded = [], []
    for candidate in facts:
        if not candidate.get("eligible") or candidate.get("value") is None:
            excluded.append(
                {
                    "trial_id": candidate["trial_id"],
                    "reason": "ineligible or missing score",
                }
            )
            continue
        matches = index.get(_key(candidate), [])
        if len(matches) != 1:
            excluded.append(
                {
                    "trial_id": candidate["trial_id"],
                    "reason": f"{len(matches)} matched {label} trials",
                }
            )
            continue
        control = matches[0]
        delta = candidate["value"] - control["value"]
        paired.append(
            {
                "trial_id": candidate["trial_id"],
                "control_trial_id": control["trial_id"],
                "adapter": candidate["adapter"],
                "condition_id": candidate["condition_id"],
                "repetition": candidate["repetition"],
                "seed": candidate["seed"],
                "metric_revision": candidate.get("metric_revision", 1),
                "value": candidate["value"],
                "control": control["value"],
                "delta": delta,
                "improvement": delta
                if candidate.get("direction", "higher") == "higher"
                else -delta,
                "relative_delta": delta / control["value"]
                if control["value"]
                else None,
                "training_overlap": candidate.get("training_overlap"),
            }
        )
    grouped = defaultdict(list)
    for pair in paired:
        grouped[
            (pair["adapter"], pair["condition_id"], pair["metric_revision"])
        ].append(pair["delta"])
    intervals = [
        {
            "adapter": key[0],
            "condition_id": key[1],
            "metric_revision": key[2],
            **uncertainty(values),
        }
        for key, values in grouped.items()
    ]
    return {"pairs": paired, "excluded": excluded, "uncertainty_by_group": intervals}


def _cases(store, pairs):
    results = {r["id"]: r for r in store.list("benchmark_result")}
    scores = {
        r["trial_id"]: r["score"]
        for r in store.list("benchmark_score_pass")
        if r.get("primary")
    }
    rows, excluded = [], []
    for pair in pairs:
        candidate = scores.get(pair["trial_id"])
        control = scores.get(pair["control_trial_id"])
        if (
            not candidate
            or not control
            or pair["trial_id"] not in results
            or pair["control_trial_id"] not in results
        ):
            excluded.append(
                {
                    "trial_id": pair["trial_id"],
                    "reason": "missing retained result or score",
                }
            )
            continue
        # Current scoring records one sample per case. Future multi-sample scores must
        # retain an explicit sample identifier to be matched rather than collapsed.
        reference = {
            (row["case_id"], row.get("sample", 0)): row for row in control["cases"]
        }
        for row in candidate["cases"]:
            match = reference.get((row["case_id"], row.get("sample", 0)))
            if not match or row.get("passed") is None or match.get("passed") is None:
                excluded.append(
                    {
                        "trial_id": pair["trial_id"],
                        "case_id": row["case_id"],
                        "reason": "unmatched or unscored case",
                    }
                )
                continue
            delta = int(row["passed"]) - int(match["passed"])
            rows.append(
                {
                    "trial_id": pair["trial_id"],
                    "control_trial_id": pair["control_trial_id"],
                    "adapter": pair["adapter"],
                    "condition_id": pair["condition_id"],
                    "metric_revision": pair["metric_revision"],
                    "case_id": row["case_id"],
                    "sample": row.get("sample", 0),
                    "candidate_passed": row["passed"],
                    "control_passed": match["passed"],
                    "delta": delta,
                    "outcome": "fixed"
                    if delta > 0
                    else "regressed"
                    if delta < 0
                    else "unchanged",
                }
            )
    case_groups = defaultdict(list)
    for row in rows:
        case_groups[
            (
                row["adapter"],
                row["condition_id"],
                row["metric_revision"],
                row["case_id"],
                row["sample"],
            )
        ].append(row["delta"])
    grouped = defaultdict(list)
    for key, deltas in case_groups.items():
        grouped[key[:3]].append(mean(deltas))
    intervals = [
        {
            "adapter": key[0],
            "condition_id": key[1],
            "metric_revision": key[2],
            "observation": "mean difference per case and sample across repetitions",
            **uncertainty(values),
        }
        for key, values in grouped.items()
    ]
    return {"pairs": rows, "excluded": excluded, "uncertainty_by_group": intervals}


def analyze(store, p):
    report = comparison(store, p["experiment_id"])
    all_facts = report["facts"]
    filters, exclude, modes = (
        p.get("filters") or {},
        p.get("exclude") or {},
        p.get("membership_mode") or {},
    )
    if any(mode not in ("any", "all") for mode in modes.values()):
        raise ValueError("Membership mode must be any or all")
    facts = [f for f in all_facts if _matches(f, filters, modes, exclude)]
    group_by = p.get("group_by") or ["adapter"]
    if not isinstance(group_by, list) or any(not isinstance(x, str) for x in group_by):
        raise ValueError("group_by must be a list of field names")
    # Conditions encode workload and fixed configuration. Never pool unlike
    # conditions or metric revisions as an implicit composite.
    group_by = list(dict.fromkeys(group_by + ["condition_id", "metric_revision"]))
    trials = {r["id"]: r for r in store.list("benchmark_result")}
    groups = {}
    for fact in facts:
        key = tuple(str(fact.get(field)) for field in group_by)
        group = groups.setdefault(
            key,
            {
                "dimensions": {field: fact.get(field) for field in group_by},
                "passed": 0,
                "expected": 0,
                "trials": 0,
                "latencies_ms": [],
            },
        )
        if not fact.get("eligible"):
            continue
        group["passed"] += fact["passed"]
        group["expected"] += fact["expected"]
        group["trials"] += 1
        for row in trials.get(fact["trial_id"], {}).get("results", []):
            elapsed = row.get("elapsed_seconds")
            if (
                row.get("phase", "measured") == "measured"
                and elapsed is not None
                and row.get("status") not in ("infrastructure_error", "cancelled")
            ):
                group["latencies_ms"].append(float(elapsed) * 1000)
    for group in groups.values():
        latencies = group.pop("latencies_ms")
        group["task_success"] = (
            group["passed"] / group["expected"] if group["expected"] else None
        )
        group["latency_ms"] = {
            "count": len(latencies),
            "median": percentile(latencies, 0.5),
            "p95": percentile(latencies, 0.95),
            "boundary": "case dispatch to terminal result",
            "includes_model_timeouts": True,
            "method": "linear interpolation of raw measured observations",
        }
    baseline = p.get("baseline")
    controls = [f for f in all_facts if f.get("adapter") == baseline]
    candidates = [f for f in facts if f.get("adapter") != baseline]
    paired = _pairs(candidates, controls, "baseline")
    direct_id = p.get("direct_adapter")
    direct = {"pairs": [], "excluded": [], "uncertainty_by_group": []}
    if direct_id is not None:
        direct_controls = [
            f
            for f in all_facts
            if f.get("adapter") == direct_id
            and f.get("production_method") == "direct_sft"
        ]
        direct = _pairs(
            [f for f in candidates if f.get("adapter") != direct_id],
            direct_controls,
            "direct SFT",
        )
    return {
        "experiment_id": p["experiment_id"],
        "facts": facts,
        "groups": list(groups.values()),
        "baseline": baseline,
        "paired": paired,
        "case_differences": _cases(store, paired["pairs"]),
        "direct_adapter": direct_id,
        "direct_sft_gap": direct,
        "metric": {
            "id": "task_success",
            "revision": 1,
            "unit": "ratio",
            "direction": "higher",
            "aggregation": "sum passed / sum expected",
            "measurement_boundary": "scored measured cases",
        },
        "warnings": [
            "Uncertainty over cases and repetitions describes different sources of variability",
            "Unknown training overlap remains visible in each fact",
        ],
    }


def handle(store, action, p):
    if action == "analysis_comparison":
        return analyze(store, p)
    raise ValueError(f"Unknown analysis action: {action}")
