"""Versioned custom workloads and reproducible experiment planning.

The module is deliberately independent of HTTP and MCP. Both call the same
service. Execution is delegated to the application's durable job dispatcher.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from subprocess import TimeoutExpired
from time import perf_counter
from typing import Any

import httpx


def canonical(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def digest(value: Any) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def validate_workload(value: dict) -> dict:
    name = value.get("name", "").strip()
    cases = value.get("cases", [])
    mode = value.get("mode", "custom_prompt")
    if not name or not isinstance(cases, list) or not cases:
        raise ValueError("A workload requires a name and at least one case")
    seen = set()
    clean = []
    for case in cases:
        if (
            not isinstance(case, dict)
            or not isinstance(case.get("id"), str)
            or not case["id"]
        ):
            raise ValueError("Every case requires a nonempty string id")
        if case["id"] in seen:
            raise ValueError(f"Duplicate case id: {case['id']}")
        seen.add(case["id"])
        if not isinstance(case.get("prompt"), str):
            raise ValueError(f"Case {case['id']} requires a prompt string")
        if "expected" not in case and mode != "performance":
            raise ValueError(
                f"Case {case['id']} requires an expected value for deterministic scoring"
            )
        if not isinstance(case.get("tags", []), list):
            raise ValueError(f"Case {case['id']} tags must be a list")
        if case.get("phase", "measured") not in ("warmup", "measured"):
            raise ValueError("Case phase must be warmup or measured")
        if case.get("phase") == "warmup" and any(
            c.get("phase", "measured") == "measured" for c in clean
        ):
            raise ValueError("Warm-up cases must precede measured cases")
        clean.append({"expected": None, **case, "tags": case.get("tags", [])})
    if not any(c.get("phase", "measured") == "measured" for c in clean):
        raise ValueError("Workload requires measured cases")
    if mode not in ("custom_prompt", "custom_agent", "performance"):
        raise ValueError(
            "Workload mode must be custom_prompt, custom_agent or performance"
        )
    return {"name": name, "mode": mode, "cases": clean}


def multiple_choice_workload(p: dict) -> dict:
    """Import a local explicit multiple-choice release without fetching data."""
    if not p.get("release") or not p.get("split"):
        raise ValueError("A pinned release and split are required")
    result = []
    for item in p.get("cases", []):
        choices = item.get("choices")
        if (
            not isinstance(choices, list)
            or not 2 <= len(choices) <= 26
            or any(not isinstance(c, str) for c in choices)
        ):
            raise ValueError("Each multiple-choice case needs 2 to 26 text choices")
        answer = item.get("answer")
        if (
            not isinstance(answer, int)
            or isinstance(answer, bool)
            or not 0 <= answer < len(choices)
        ):
            raise ValueError("Multiple-choice answer must be a zero-based index")
        if not isinstance(item.get("question"), str):
            raise ValueError("Multiple-choice question must be text")
        labels = [chr(65 + i) for i in range(len(choices))]
        prompt = (
            item["question"]
            + "\n"
            + "\n".join(f"{label}. {choice}" for label, choice in zip(labels, choices))
            + "\nAnswer with the option letter."
        )
        result.append(
            {
                "id": item.get("id"),
                "prompt": prompt,
                "expected": labels[answer],
                "tags": item.get("tags", []),
            }
        )
    workload = validate_workload({"name": p.get("name", ""), "cases": result})
    return {
        **workload,
        "origin": "local_multiple_choice",
        "release": p["release"],
        "split": p["split"],
        "source_digest": digest(p.get("cases", [])),
    }


def preview_experiment(spec: dict) -> dict:
    """Expand a frozen selection into conditions and explicit excluded cells.

    Each axis item is an object with an id, available flag, and optional
    reason. Adapters specify target_base and readiness evidence. Unknown
    adapter compatibility is excluded until explicitly verified.
    """
    axes = ("bases", "engines", "harnesses", "generation_presets", "workloads")
    defaults = {
        "harnesses": [{"id": "direct"}],
        "generation_presets": [{"id": "default"}],
    }
    items = {}
    for axis in axes:
        values = spec.get(axis, defaults.get(axis, []))
        if not isinstance(values, list) or not values:
            raise ValueError(f"{axis} requires at least one selection")
        if any(
            not isinstance(v, dict) or not isinstance(v.get("id"), str) or not v["id"]
            for v in values
        ):
            raise ValueError(f"{axis} entries require an id")
        items[axis] = list({x["id"]: x for x in values}.values())
    reps = spec.get("repetitions", 1)
    if not isinstance(reps, int) or isinstance(reps, bool) or not 1 <= reps <= 10000:
        raise ValueError("repetitions must be an integer from 1 to 10000")
    seeds = spec.get("seeds", list(range(reps)))
    if (
        not isinstance(seeds, list)
        or len(seeds) != reps
        or any(not isinstance(s, int) for s in seeds)
    ):
        raise ValueError("seeds must contain one integer per repetition")
    adapters = spec.get("adapters", [])
    if not isinstance(adapters, list) or any(
        not isinstance(a, dict) or not a.get("id") for a in adapters
    ):
        raise ValueError("adapters must be objects with ids")
    adapters = list({a["id"]: a for a in adapters}.values())
    if math.prod(len(items[a]) for a in axes) * (1 + len(adapters)) > spec.get(
        "max_cells", 10000
    ):
        raise ValueError("The theoretical matrix exceeds the cell budget")
    cells, conditions = [], []
    from .experiments import selections

    for combo in selections(spec, axes, items):
        selected = dict(zip(axes, combo))
        condition = {k: v["id"] for k, v in selected.items()}
        condition_id = digest(condition)[:20]
        conditions.append({"id": condition_id, **condition})
        shared_reason = next(
            (
                x.get("reason", "Unavailable selection")
                for x in combo
                if x.get("available") is False
            ),
            None,
        )
        binding = selected["engines"].get("binding")
        if (
            not shared_reason
            and not binding
            and (
                selected["bases"].get("supported_engines") is not None
                and selected["engines"]["id"]
                not in selected["bases"]["supported_engines"]
            )
        ):
            shared_reason = (
                "Base format or architecture is unsupported by the selected engine"
            )
        if (
            not shared_reason
            and binding
            and (
                binding["model_id"] != selected["bases"]["id"]
                or binding["model_digest"] != selected["bases"].get("digest")
            )
        ):
            shared_reason = (
                "Managed server is bound to a different model or model revision"
            )
        if not shared_reason and binding and selected["harnesses"]["id"] != "direct":
            shared_reason = "Managed servers currently support the direct harness only"
        if (
            selected["workloads"].get("mode") == "custom_agent"
            and selected["harnesses"]["id"] != "agent-readonly"
        ):
            shared_reason = "Custom agent workload requires the read-only agent harness"
        elif (
            selected["workloads"].get("mode") != "custom_agent"
            and selected["harnesses"]["id"] == "agent-readonly"
        ):
            shared_reason = "Read-only agent harness requires a custom agent workload"
        base = selected["bases"]["id"]
        for adapter in [None] + adapters:
            # A specialist targeting a different selected base is not a cell for this condition.
            if (
                adapter
                and adapter.get("target_base")
                and adapter["target_base"] != base
            ):
                continue
            reason = shared_reason
            if adapter and not reason:
                if binding and (
                    binding.get("adapter_id") != adapter["id"]
                    or binding.get("adapter_digest") != adapter.get("digest")
                ):
                    reason = "Managed server is bound to a different adapter or adapter revision"
                elif adapter.get("available") is False:
                    reason = adapter.get("reason", "Adapter files are unavailable")
                elif not adapter.get("target_base"):
                    reason = "Adapter target base is unknown. Verify lineage and compatibility first."
                elif adapter.get("compatible") is not True:
                    reason = adapter.get(
                        "reason", "Adapter compatibility has not been verified"
                    )
                elif (
                    adapter.get("supported_engines") is not None
                    and selected["engines"]["id"] not in adapter["supported_engines"]
                ):
                    reason = "Adapter is unsupported by the selected engine"
                elif adapter.get("isolation_failed") or selected["engines"][
                    "id"
                ] in adapter.get("isolation_failed_engines", []):
                    reason = "Adapter isolation probe failed"
            cell = {
                "condition_id": condition_id,
                "base": base,
                "adapter": adapter["id"] if adapter else None,
                "eligible": reason is None,
                "reason": reason,
                "repetitions": reps,
            }
            if adapter:
                cell["training_overlap"] = adapter.get("overlap_by_workload", {}).get(
                    selected["workloads"]["id"], {"status": "unknown", "case_ids": []}
                )
            cell["id"] = digest(
                {"condition": condition_id, "adapter": cell["adapter"]}
            )[:20]
            cells.append(cell)
    eligible = [c for c in cells if c["eligible"]]
    counts = {
        "conditions": len(conditions),
        "cells": len(cells),
        "eligible_cells": len(eligible),
        "excluded_cells": len(cells) - len(eligible),
        "controls": sum(c["adapter"] is None for c in eligible),
        "trials": len(eligible) * reps,
        "matched_pairs": sum(
            c["adapter"] is not None
            and any(
                x["condition_id"] == c["condition_id"]
                and x["adapter"] is None
                and x["eligible"]
                for x in cells
            )
            for c in eligible
        )
        * reps,
    }
    case_counts = {w["id"]: w.get("case_count", 0) for w in items["workloads"]}
    cond_workload = {c["id"]: c["workloads"] for c in conditions}
    counts["measured_case_executions"] = sum(
        case_counts[cond_workload[c["condition_id"]]] * reps for c in eligible
    )
    return {
        "conditions": conditions,
        "cells": cells,
        "counts": counts,
        "seeds": seeds,
        "manifest_hash": digest(
            {"spec": spec, "conditions": conditions, "cells": cells, "seeds": seeds}
        ),
    }


def score_case(output: Any, expected: Any, rule: dict) -> bool:
    kind = rule.get("kind", "exact")
    if kind == "exact":
        return output == expected
    if kind == "normalized":
        return " ".join(str(output).casefold().split()) == " ".join(
            str(expected).casefold().split()
        )
    if kind == "numeric_tolerance":
        try:
            return (
                math.isfinite(float(output))
                and math.isfinite(float(expected))
                and abs(float(output) - float(expected))
                <= float(rule.get("tolerance", 0))
            )
        except (TypeError, ValueError):
            return False
    raise ValueError(f"Unsupported deterministic scorer: {kind}")


def score_results(results: list[dict], cases: list[dict], rule: dict) -> dict:
    """Score measured case outcomes with explicit expected coverage."""
    expected = {c["id"]: c for c in cases}
    measured = [r for r in results if r.get("phase", "measured") == "measured"]
    by_case = {r["case_id"]: r for r in measured}
    if len(by_case) != len(measured):
        raise ValueError("Duplicate measured result for case")
    unknown = set(by_case) - set(expected)
    if unknown:
        raise ValueError(f"Unknown result case: {sorted(unknown)[0]}")
    rows, infrastructure_failure = [], False
    for key, case in expected.items():
        result = by_case.get(key)
        if result is None:
            rows.append({"case_id": key, "status": "missing", "passed": None})
            infrastructure_failure = True
            continue
        status = result.get("status", "succeeded")
        if status in ("infrastructure_error", "cancelled"):
            infrastructure_failure = True
            passed = None
        elif status == "succeeded":
            passed = score_case(result.get("output"), case["expected"], rule)
        elif status in ("timeout", "invalid", "model_error"):
            passed = False
        else:
            raise ValueError(f"Unknown case status: {status}")
        rows.append({"case_id": key, "status": status, "passed": passed})
    passed = sum(r["passed"] is True for r in rows)
    return {
        "cases": rows,
        "passed": passed,
        "expected": len(expected),
        "coverage_complete": not infrastructure_failure,
        "task_success": passed / len(expected)
        if expected and not infrastructure_failure
        else None,
        "metric": {
            "id": "task_success",
            "revision": 1,
            "unit": "ratio",
            "direction": "higher",
            "aggregation": "passed/expected",
        },
    }


def pass_at_k(n: int, c: int, k: int) -> float:
    if not (0 <= c <= n and 1 <= k <= n):
        raise ValueError("Require 0 <= correct <= samples and 1 <= k <= samples")
    return 1 - (math.comb(n - c, k) / math.comb(n, k) if n - c >= k else 0)


def paired_comparison(facts: list[dict], baseline: str | None = None) -> dict:
    """Pair trial observations using the condition, repetition and seed."""
    controls = {
        (f["condition_id"], f["repetition"], f["seed"], f.get("metric_revision", 1)): f
        for f in facts
        if f.get("adapter") == baseline
        and f.get("eligible", True)
        and f.get("value") is not None
    }
    rows, excluded = [], []
    for fact in facts:
        if fact.get("adapter") == baseline:
            continue
        key = (
            fact["condition_id"],
            fact["repetition"],
            fact["seed"],
            fact.get("metric_revision", 1),
        )
        control = controls.get(key)
        if (
            not fact.get("eligible", True)
            or fact.get("value") is None
            or control is None
        ):
            excluded.append(
                {
                    "fact": fact,
                    "reason": "Ineligible, missing value, or no matched target control",
                }
            )
            continue
        delta = fact["value"] - control["value"]
        rows.append(
            {
                **fact,
                "control": control["value"],
                "delta": delta,
                "improvement": delta
                if fact.get("direction", "higher") == "higher"
                else -delta,
                "relative_delta": delta / control["value"]
                if control["value"]
                else None,
            }
        )
    return {
        "pairs": rows,
        "excluded": excluded,
        "count": len(rows),
        "mean_delta": sum(r["delta"] for r in rows) / len(rows) if rows else None,
    }


# Shared application interface. All mutation routes and MCP tools call these
# same functions, and execution is performed by the supervised worker.
ACTIONS = {
    "benchmark_workload_create": "write",
    "benchmark_multiple_choice_import": "write",
    "benchmark_preview": "read",
    "benchmark_freeze": "write",
    "benchmark_launch": "run",
    "benchmark_trial": "run",
    "benchmark_score": "write",
    "benchmark_score_judge": "run",
    "benchmark_comparison": "read",
    "benchmark_export": "read",
    "benchmark_view_save": "write",
    "benchmark_views": "read",
    "benchmark_probe": "run",
    "benchmark_isolation_probe": "run",
    "benchmark_isolation_failure": "write",
}


def _asset(store, ident, expected_kind):
    from .catalog import Catalog

    asset = Catalog(store).get_asset(ident)
    if asset["kind"] != expected_kind:
        raise ValueError(f"{ident} is not a {expected_kind}")
    replica = next(
        (r for r in asset.get("replicas", []) if r["status"] == "verified"), None
    )
    if not replica:
        raise ValueError(f"{expected_kind} {ident} has no verified replica")
    return asset, replica


def _resolve(store, p):
    """Resolve IDs from persisted records, disregarding client claims of support."""
    spec = json.loads(canonical(p))
    spec.pop("id", None)
    spec.pop("expected_manifest_hash", None)
    bases = []
    for selection in p.get("bases", []):
        ident = selection if isinstance(selection, str) else selection["id"]
        try:
            asset, replica = _asset(store, ident, "model")
            from pathlib import Path

            supported = ["transformers-local"]
            try:
                cfg = json.loads((Path(replica["path"]) / "config.json").read_text())
                if (
                    cfg.get("model_type") == "gpt2"
                    and (Path(replica["path"]) / "model.safetensors").is_file()
                ):
                    supported.append("torch-gpt2-local")
            except (OSError, ValueError):
                pass
            bases.append(
                {
                    "id": ident,
                    "digest": asset["manifest_digest"],
                    "path": replica["path"],
                    "supported_engines": supported,
                }
            )
        except ValueError as exc:
            bases.append({"id": ident, "available": False, "reason": str(exc)})
    spec["bases"] = bases
    workloads = []
    for selection in p.get("workloads", []):
        ident = selection if isinstance(selection, str) else selection["id"]
        workload = store.get(ident, "benchmark_workload")
        workloads.append(
            {
                "id": ident,
                "case_count": sum(
                    c.get("phase", "measured") == "measured" for c in workload["cases"]
                ),
                "mode": workload.get("mode", "custom_prompt"),
                "digest": digest(workload["cases"]),
            }
        )
    spec["workloads"] = workloads
    # Freeze exact managed-server identity and configuration in the plan.
    engines = []
    for selection in p.get("engines", []):
        ident = selection if isinstance(selection, str) else selection["id"]
        if ident in ("transformers-local", "torch-gpt2-local"):
            engines.append({"id": ident})
        elif ident.startswith("server:"):
            try:
                from .engines import server_binding

                binding = server_binding(store, ident.removeprefix("server:"))
                engines.append({"id": ident, "binding": binding})
                for base in bases:
                    if (
                        base.get("id") == binding["model_id"]
                        and base.get("digest") == binding["model_digest"]
                    ):
                        base["supported_engines"].append(ident)
            except (ValueError, KeyError) as exc:
                engines.append({"id": ident, "available": False, "reason": str(exc)})
        else:
            engines.append(
                {
                    "id": ident,
                    "available": False,
                    "reason": "Engine is not installed or verified",
                }
            )
    spec["engines"] = engines
    for axis, default in [("harnesses", "direct"), ("generation_presets", "default")]:
        resolved = []
        for selection in p.get(axis, [{"id": default}]):
            ident = selection if isinstance(selection, str) else selection["id"]
            resolved.append(
                {"id": ident}
                if ident == default
                or (axis == "harnesses" and ident == "agent-readonly")
                else {
                    "id": ident,
                    "available": False,
                    "reason": f"{axis} selection is not registered",
                }
            )
        spec[axis] = resolved
    adapters = []
    observations = store.list("benchmark_probe")
    isolation_failures = store.list("benchmark_isolation_failure")
    for selection in p.get("adapters", []):
        ident = selection if isinstance(selection, str) else selection["id"]
        try:
            asset, replica = _asset(store, ident, "adapter")
            metadata = asset.get("metadata", {})
            target = (
                metadata.get("target_base_id")
                or metadata.get("target_base")
                or metadata.get("base_id")
            )
            supported_engines = sorted(
                {
                    o.get("engine_id", "transformers-local")
                    for o in observations
                    if o.get("adapter_id") == ident
                    and o.get("base_id") == target
                    and o.get("adapter_digest") == asset["manifest_digest"]
                    and any(
                        b.get("id") == target
                        and b.get("digest") == o.get("base_digest")
                        for b in bases
                    )
                    and o.get("passed")
                    and (
                        not (o.get("engine_id") or "").startswith("server:")
                        or any(
                            engine["id"] == o["engine_id"]
                            and engine.get("binding")
                            and o.get("engine_binding_digest")
                            == digest(engine["binding"])
                            for engine in engines
                        )
                    )
                }
            )
            successful = bool(supported_engines)
            applicable_failures = [
                o
                for o in isolation_failures
                if o["adapter_id"] == ident
                and o["base_id"] == target
                and o["adapter_digest"] == asset["manifest_digest"]
            ]
            isolation_failed = any(not o.get("engine_id") for o in applicable_failures)
            isolation_failed_engines = sorted(
                {o["engine_id"] for o in applicable_failures if o.get("engine_id")}
            )
            overlap_by_workload = {}
            training_datasets = []
            if metadata.get("mix_id"):
                try:
                    mix = store.get(metadata["mix_id"], "training_mix")
                    if mix.get("digest") != metadata.get("mix_digest"):
                        raise ValueError("Training mix digest changed")
                    training_prompts = set()
                    for entry in mix["items"]:
                        data = store.get(entry["data_id"], "prepared_data")
                        if data.get("digest") != entry["digest"]:
                            raise ValueError("Prepared data digest changed")
                        training_datasets.append(data["dataset_id"])
                        training_prompts.update(row["prompt"] for row in data["train"])
                    for workload in workloads:
                        cases = store.get(workload["id"], "benchmark_workload")["cases"]
                        ids = [
                            case["id"]
                            for case in cases
                            if case["prompt"] in training_prompts
                        ]
                        overlap_by_workload[workload["id"]] = {
                            "status": "contaminated" if ids else "no_exact_match",
                            "case_ids": ids,
                        }
                except (ValueError, KeyError):
                    overlap_by_workload = {}
            adapters.append(
                {
                    "id": ident,
                    "target_base": target,
                    "compatible": successful,
                    "overlap_by_workload": overlap_by_workload,
                    "training_datasets": training_datasets,
                    "isolation_failed": isolation_failed,
                    "isolation_failed_engines": isolation_failed_engines,
                    "supported_engines": supported_engines,
                    "digest": asset["manifest_digest"],
                    "path": replica["path"],
                    "reason": "No successful activation probe for this adapter and target",
                }
            )
        except ValueError as exc:
            adapters.append({"id": ident, "available": False, "reason": str(exc)})
    spec["adapters"] = adapters
    return spec


def _plan(store, p):
    from .experiments import expand_specialists, snapshot

    spec = _resolve(store, expand_specialists(store, p))
    spec["runtime"] = snapshot()
    for item in spec["bases"] + spec["adapters"]:
        item.pop("path", None)
    return spec, preview_experiment(spec)


def _check_server_binding(store, item):
    """Revalidate the exact server, assets and installation frozen in a plan."""
    from .engines import server_binding

    ident = item["id"]
    expected = item.get("binding")
    if not ident.startswith("server:") or not expected:
        raise ValueError("Managed server was not available in the frozen plan")
    current = server_binding(store, ident.removeprefix("server:"))
    if current != expected:
        raise ValueError("Managed server changed since preview. Review a new plan.")
    return current


def handle(store, action, p):
    if action == "benchmark_workload_create":
        return store.put("benchmark_workload", validate_workload(p))
    if action == "benchmark_multiple_choice_import":
        return store.put("benchmark_workload", multiple_choice_workload(p))
    if action == "benchmark_preview":
        spec, plan = _plan(store, p)
        return {**plan, "resolved": spec}
    if action == "benchmark_freeze":
        spec, plan = _plan(store, p)
        if (
            p.get("expected_manifest_hash")
            and p["expected_manifest_hash"] != plan["manifest_hash"]
        ):
            raise ValueError(
                "Preview changed. Review the updated plan before freezing."
            )
        return store.put(
            "benchmark_experiment",
            {
                "spec": spec,
                "selection": {
                    k: v for k, v in p.items() if k != "expected_manifest_hash"
                },
                "plan": plan,
                "state": "frozen",
                "manifest_hash": plan["manifest_hash"],
            },
        )
    if action == "benchmark_launch":
        exp = store.get(p["id"], "benchmark_experiment")
        from .experiments import launch

        used = {
            c["engines"]
            for c in exp["plan"]["conditions"]
            if any(
                cell["condition_id"] == c["id"] and cell["eligible"]
                for cell in exp["plan"]["cells"]
            )
        }
        for item in exp["spec"]["engines"]:
            if item["id"] in used and item["id"].startswith("server:"):
                _check_server_binding(store, item)
        return launch(store, exp, p.get("job_budget", 10000))
    if action == "benchmark_probe":
        base, _ = _asset(store, p["base_id"], "model")
        adapter, _ = _asset(store, p["adapter_id"], "adapter")
        target = (
            adapter.get("metadata", {}).get("target_base_id")
            or adapter.get("metadata", {}).get("target_base")
            or adapter.get("metadata", {}).get("base_id")
        )
        if target != base["id"]:
            raise ValueError("Adapter declared target does not match the selected base")
        engine_id = p.get("engine_id", "transformers-local")
        binding = None
        if engine_id.startswith("server:"):
            from .engines import server_binding

            binding = server_binding(store, engine_id.removeprefix("server:"))
            if (
                binding["model_id"] != base["id"]
                or binding["model_digest"] != base["manifest_digest"]
                or binding.get("adapter_id") != adapter["id"]
                or binding.get("adapter_digest") != adapter["manifest_digest"]
            ):
                raise ValueError(
                    "Managed server is not bound to the selected model and adapter revisions"
                )
        elif engine_id not in ("transformers-local", "torch-gpt2-local"):
            raise ValueError("Unsupported engine")
        return store.enqueue(
            action,
            {
                "engine_id": engine_id,
                "base_id": base["id"],
                "base_digest": base["manifest_digest"],
                "adapter_id": adapter["id"],
                "adapter_digest": adapter["manifest_digest"],
                "prompt": p.get("prompt", "Hello"),
                **({"engine_binding": binding} if binding else {}),
            },
        )
    if action == "benchmark_isolation_probe":
        base, _ = _asset(store, p["base_id"], "model")
        a, _ = _asset(store, p["adapter_a"], "adapter")
        b, _ = _asset(store, p["adapter_b"], "adapter")
        if a["id"] == b["id"]:
            raise ValueError("Choose two distinct adapters")
        for adapter in (a, b):
            meta = adapter.get("metadata", {})
            target = (
                meta.get("target_base_id")
                or meta.get("target_base")
                or meta.get("base_id")
            )
            if target != base["id"]:
                raise ValueError("Both adapters must target the selected base")
        return store.enqueue(
            action,
            {
                "base_id": base["id"],
                "base_digest": base["manifest_digest"],
                "adapter_a": a["id"],
                "adapter_a_digest": a["manifest_digest"],
                "adapter_b": b["id"],
                "adapter_b_digest": b["manifest_digest"],
                "prompt": p.get("prompt", "hello"),
                "tolerance": p.get("tolerance", 1e-5),
            },
        )
    if action == "benchmark_isolation_failure":
        if not p.get("adapter_id") or not p.get("base_id") or not p.get("evidence"):
            raise ValueError("Adapter, base and failure evidence are required")
        base, _ = _asset(store, p["base_id"], "model")
        adapter, _ = _asset(store, p["adapter_id"], "adapter")
        return store.put(
            "benchmark_isolation_failure",
            {
                "base_id": base["id"],
                "base_digest": base["manifest_digest"],
                "adapter_id": adapter["id"],
                "adapter_digest": adapter["manifest_digest"],
                "evidence": p["evidence"],
                "outcome": "failed",
            },
        )
    if action == "benchmark_score":
        trial = store.get(p["trial_id"], "benchmark_result")
        workload = store.get(trial["workload_id"], "benchmark_workload")
        if workload.get("mode") == "performance":
            raise ValueError(
                "Performance workloads have no reference-answer score to re-score"
            )
        rule = p.get("rule", {"kind": "exact"})
        if rule.get("kind") == "judge":
            if not rule.get("profile_id") or not rule.get("rubric"):
                raise ValueError(
                    "Judge scoring requires an explicit profile and rubric"
                )
            return store.enqueue(
                "benchmark_score_judge", {"trial_id": trial["id"], "rule": rule}
            )
        score = score_results(
            trial["results"],
            [c for c in workload["cases"] if c.get("phase", "measured") == "measured"],
            rule,
        )
        return store.put(
            "benchmark_score_pass",
            {
                "trial_id": trial["id"],
                "experiment_id": trial["experiment_id"],
                "rule": rule,
                "score": score,
                "primary": False,
            },
        )
    if action == "benchmark_comparison":
        return comparison(
            store,
            p["id"],
            p.get("baseline"),
            p.get("filters", {}),
            p.get("group_by", []),
        )
    if action == "benchmark_export":
        report = comparison(
            store,
            p["id"],
            p.get("baseline"),
            p.get("filters", {}),
            p.get("group_by", []),
        )
        fmt = p.get("format", "json")
        if fmt == "json":
            manifest = {
                "version": 1,
                "experiment_id": p["id"],
                "filters": p.get("filters", {}),
                "baseline": p.get("baseline"),
                "group_by": p.get("group_by", []),
                "metric": {
                    "id": "task_success",
                    "revision": 1,
                    "unit": "ratio",
                    "direction": "higher",
                    "aggregation": "passed/expected",
                },
                "report": report,
            }
            if p.get("include_raw") is True:
                manifest["raw_results"] = [
                    r
                    for r in store.list("benchmark_result")
                    if r.get("experiment_id") == p["id"]
                ]
            return {
                "filename": "comparison.json",
                "media_type": "application/json",
                "content": json.dumps(manifest, indent=2, ensure_ascii=False),
            }
        if fmt == "csv":
            columns = [
                "trial_id",
                "condition_id",
                "adapter",
                "repetition",
                "seed",
                "passed",
                "expected",
                "value",
                "eligible",
                "coverage",
            ]
            buffer = io.StringIO(newline="")
            writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(report["facts"])
            return {
                "filename": "comparison.csv",
                "media_type": "text/csv",
                "content": buffer.getvalue(),
            }
        raise ValueError("Export format must be csv or json")
    if action == "benchmark_view_save":
        if not p.get("experiment_id"):
            raise ValueError("experiment_id is required")
        store.get(p["experiment_id"], "benchmark_experiment")
        body = dict(p)
        body.setdefault(
            "metric_definition",
            {
                "id": "task_success",
                "revision": 1,
                "unit": "ratio",
                "direction": "higher",
                "aggregation": "passed/expected",
            },
        )
        return store.put("benchmark_view", body)
    if action == "benchmark_views":
        return {"items": store.list("benchmark_view")}
    if action in ("benchmark_trial", "benchmark_score_judge"):
        raise ValueError(
            "These jobs are created through benchmark_launch or benchmark_score"
        )
    raise ValueError(f"Unknown benchmark action {action}")


def comparison(store, experiment_id, baseline=None, filters=None, group_by=None):
    exp = store.get(experiment_id, "benchmark_experiment")
    trials = [
        r
        for r in store.list("benchmark_result")
        if r.get("experiment_id") == experiment_id
    ]
    passes = store.list("benchmark_score_pass")
    facts = []
    from .catalog import Catalog

    catalog = Catalog(store)
    adapter_metadata = {}
    isolation_failures = store.list("benchmark_isolation_failure")
    for trial in trials:
        score = next(
            (
                s["score"]
                for s in passes
                if s["trial_id"] == trial["id"] and s.get("primary")
            ),
            None,
        )
        if not score:
            continue
        if trial["adapter"] and trial["adapter"] not in adapter_metadata:
            adapter_metadata[trial["adapter"]] = catalog.get_asset(
                trial["adapter"]
            ).get("metadata", {})
        metadata = adapter_metadata.get(trial["adapter"], {})
        selection = next(
            (x for x in exp["spec"]["adapters"] if x["id"] == trial["adapter"]), {}
        )
        trial_engine = next(
            (
                c["engines"]
                for c in exp["plan"]["conditions"]
                if c["id"] == trial["condition_id"]
            ),
            None,
        )
        failure = next(
            (
                f
                for f in isolation_failures
                if f["adapter_id"] == trial["adapter"]
                and f["adapter_digest"] == selection.get("digest")
                and f["base_id"] == selection.get("target_base")
                and (not f.get("engine_id") or f["engine_id"] == trial_engine)
            ),
            None,
        )
        facts.append(
            {
                "isolation_failure": failure,
                "training_datasets": selection.get("training_datasets", []),
                "production_method": metadata.get("production_method"),
                "passed": score["passed"],
                "expected": score["expected"],
                "trial_id": trial["id"],
                "condition_id": trial["condition_id"],
                "adapter": trial["adapter"],
                "repetition": trial["repetition"],
                "seed": trial["seed"],
                "value": score["task_success"],
                "eligible": score["coverage_complete"]
                and not trial.get("isolation_failed", False)
                and not failure
                and (
                    trial.get("training_overlap", {}).get("status")
                    if isinstance(trial.get("training_overlap", {}), dict)
                    else trial.get("training_overlap")
                )
                != "contaminated",
                "metric_revision": 1,
                "direction": "higher",
                "training_overlap": trial.get("training_overlap", "unknown"),
                "seed_honored": trial.get("seed_honored", False),
                "coverage": f"{sum(c['status'] != 'missing' for c in score['cases'])}/{score['expected']}",
            }
        )
    all_facts = list(facts)
    filters = filters or {}
    for dimension, selected in filters.items():
        if not isinstance(selected, list):
            raise ValueError("Each filter selection must be a list")
        if selected:
            # Membership testing avoids multiplying facts in multi-dataset filters.
            facts = (
                [
                    f
                    for f in facts
                    if any(x in f.get(dimension, []) for x in selected)
                    if isinstance(f.get(dimension), list)
                ]
                if dimension == "training_datasets"
                else [f for f in facts if f.get(dimension) in selected]
            )
    groups = {}
    for fact in facts:
        key = tuple(str(fact.get(field)) for field in (group_by or []))
        if fact["eligible"]:
            row = groups.setdefault(
                key,
                {
                    "dimensions": dict(zip(group_by or [], key)),
                    "passed": 0,
                    "expected": 0,
                    "trials": 0,
                },
            )
            row["passed"] += fact["passed"]
            row["expected"] += fact["expected"]
            row["trials"] += 1
    for row in groups.values():
        row["task_success"] = (
            row["passed"] / row["expected"] if row["expected"] else None
        )
    return {
        "experiment_id": experiment_id,
        "facts": facts,
        "comparison": paired_comparison(
            facts
            + [f for f in all_facts if f.get("adapter") == baseline and f not in facts],
            baseline,
        ),
        "groups": list(groups.values()),
        "plan": exp["plan"],
    }


def _inference(
    base_path,
    adapter_path,
    prompt,
    seed,
    max_new_tokens,
    timeout,
    engine="transformers-local",
):
    import subprocess
    import sys

    module = (
        ["lorafactory.ml_cli", "infer"]
        if engine == "transformers-local"
        else ["lorafactory.torch_gpt2"]
        if engine == "torch-gpt2-local"
        else None
    )
    if not module:
        raise ValueError("Unsupported inference engine")
    command = [
        sys.executable,
        "-m",
        *module,
        "--base",
        str(base_path),
        "--prompt",
        prompt,
        "--max-new-tokens",
        str(max_new_tokens),
    ]
    if adapter_path:
        command += ["--adapter", str(adapter_path)]
    result = subprocess.run(
        command, capture_output=True, text=True, timeout=timeout, check=False
    )
    if result.returncode:
        raise RuntimeError(
            f"Inference failed (exit {result.returncode}): {result.stderr[-2000:]}"
        )
    try:
        return json.loads(result.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Inference returned malformed JSON") from exc


def execute(store, action, p, job_id):
    from .catalog import Catalog

    catalog = Catalog(store)
    if action == "benchmark_probe":
        base = catalog.resolve_verified(p["base_id"], p["base_digest"])
        adapter = catalog.resolve_verified(p["adapter_id"], p["adapter_digest"])
        engine_id = p.get("engine_id", "transformers-local")
        if engine_id.startswith("server:"):
            from .engines import infer

            binding = _check_server_binding(
                store, {"id": engine_id, "binding": p.get("engine_binding")}
            )
            result = infer(
                store,
                binding,
                p["prompt"],
                adapter_id=p["adapter_id"],
                seed=0,
                max_new_tokens=1,
                timeout=120,
            )
        else:
            result = _inference(
                base["path"],
                adapter["path"],
                p["prompt"],
                0,
                1,
                120,
                engine_id,
            )
        if not result.get("active_adapter") or (
            engine_id.startswith("server:")
            and result["active_adapter"] != p["adapter_id"]
        ):
            raise ValueError("Engine did not acknowledge adapter activation")
        return store.put(
            "benchmark_probe",
            {
                "engine_id": p.get("engine_id", "transformers-local"),
                "base_id": p["base_id"],
                "base_digest": p["base_digest"],
                "adapter_id": p["adapter_id"],
                "adapter_digest": p["adapter_digest"],
                "passed": True,
                "evidence": result.get("active_adapter"),
                **(
                    {"engine_binding_digest": digest(binding)}
                    if engine_id.startswith("server:")
                    else {}
                ),
            },
        )
    if action == "benchmark_isolation_probe":
        import subprocess
        import sys

        base = catalog.resolve_verified(p["base_id"], p["base_digest"])
        a = catalog.resolve_verified(p["adapter_a"], p["adapter_a_digest"])
        b = catalog.resolve_verified(p["adapter_b"], p["adapter_b_digest"])
        store.progress(job_id, 0.05, "Running repeated-prefix isolation references")
        command = [
            sys.executable,
            "-m",
            "lorafactory.isolation_probe",
            "--base",
            base["path"],
            "--adapter-a",
            a["path"],
            "--adapter-b",
            b["path"],
            "--prompt",
            p["prompt"],
            "--tolerance",
            str(p["tolerance"]),
        ]
        process = subprocess.run(command, capture_output=True, text=True, timeout=600)
        if process.returncode:
            raise ValueError(
                "Isolation probe could not complete: " + process.stderr[-2000:]
            )
        try:
            evidence = json.loads(process.stdout)
        except ValueError as exc:
            raise ValueError("Isolation probe returned malformed evidence") from exc
        observation = store.put(
            "benchmark_isolation_probe",
            {
                **p,
                "engine_id": "torch-gpt2-local",
                "evidence": evidence,
                "passed": bool(evidence.get("passed")),
                "job_id": job_id,
            },
        )
        if not observation["passed"]:
            for key in ("adapter_a", "adapter_b"):
                store.put(
                    "benchmark_isolation_failure",
                    {
                        "base_id": p["base_id"],
                        "base_digest": p["base_digest"],
                        "adapter_id": p[key],
                        "adapter_digest": p[key + "_digest"],
                        "engine_id": "torch-gpt2-local",
                        "evidence": evidence,
                        "outcome": "failed",
                        "probe_id": observation["id"],
                    },
                )
        return observation
    if action == "benchmark_score_judge":
        from .profiles import invoke

        trial = store.get(p["trial_id"], "benchmark_result")
        workload = store.get(trial["workload_id"], "benchmark_workload")
        rule = p["rule"]
        results = {
            r["case_id"]: r
            for r in trial["results"]
            if r.get("phase", "measured") == "measured"
        }
        rows, details = [], []
        cases = [
            c for c in workload["cases"] if c.get("phase", "measured") == "measured"
        ]
        for index, case in enumerate(cases):
            store.progress(
                job_id, index / len(cases), f"Judging case {index + 1}/{len(cases)}"
            )
            result = results.get(case["id"])
            if result is None or result.get("status") in (
                "infrastructure_error",
                "cancelled",
            ):
                rows.append(
                    {
                        "case_id": case["id"],
                        "status": "infrastructure_error",
                        "passed": None,
                    }
                )
            elif result.get("status") != "succeeded":
                rows.append(
                    {"case_id": case["id"], "status": result["status"], "passed": False}
                )
            else:
                payload = {
                    "rubric": rule["rubric"],
                    "prompt": case["prompt"],
                    "output": result["output"],
                    "response_schema": {"passed": "boolean", "rationale": "string"},
                }
                if rule.get("include_reference"):
                    payload["reference"] = case["expected"]
                judged = invoke(store, rule["profile_id"], "judge", payload)
                response = judged.get("response")
                if not isinstance(response, dict) or not isinstance(
                    response.get("passed"), bool
                ):
                    raise ValueError(
                        f"Judge returned no boolean passed value for case {case['id']}"
                    )
                rows.append(
                    {
                        "case_id": case["id"],
                        "status": "succeeded",
                        "passed": response["passed"],
                    }
                )
                details.append(
                    {
                        "case_id": case["id"],
                        "response": response,
                        "model": judged.get("model"),
                        "usage": judged.get("usage"),
                    }
                )
        complete = all(r["passed"] is not None for r in rows)
        passed = sum(r["passed"] is True for r in rows)
        score = {
            "cases": rows,
            "passed": passed,
            "expected": len(rows),
            "coverage_complete": complete,
            "task_success": passed / len(rows) if rows and complete else None,
            "metric": {
                "id": "task_success",
                "revision": 1,
                "unit": "ratio",
                "direction": "higher",
                "aggregation": "passed/expected",
            },
        }
        return store.put(
            "benchmark_score_pass",
            {
                "trial_id": trial["id"],
                "experiment_id": trial["experiment_id"],
                "rule": rule,
                "score": score,
                "primary": False,
                "judge_details": details,
            },
        )
    if action != "benchmark_trial":
        raise ValueError(f"Unknown benchmark job {action}")
    exp = store.get(p["experiment_id"], "benchmark_experiment")
    cell = p["cell"]
    condition = next(
        c for c in exp["plan"]["conditions"] if c["id"] == cell["condition_id"]
    )
    base_spec = next(x for x in exp["spec"]["bases"] if x["id"] == cell["base"])
    base = catalog.resolve_verified(base_spec["id"], base_spec["digest"])
    adapter = None
    if cell["adapter"]:
        item = next(x for x in exp["spec"]["adapters"] if x["id"] == cell["adapter"])
        adapter = catalog.resolve_verified(item["id"], item["digest"])
    engine_id = condition["engines"]
    binding = None
    if engine_id.startswith("server:"):
        selected = next(x for x in exp["spec"]["engines"] if x["id"] == engine_id)
        binding = _check_server_binding(store, selected)
        if (
            binding["model_id"] != cell["base"]
            or binding["model_digest"] != base_spec["digest"]
            or (
                cell["adapter"] is not None
                and (
                    binding.get("adapter_id") != cell["adapter"]
                    or binding.get("adapter_digest") != item["digest"]
                )
            )
        ):
            raise ValueError("Frozen server does not match the trial inputs")
        if condition["harnesses"] != "direct":
            raise ValueError(
                "Managed servers currently support the direct harness only"
            )
    workload = store.get(condition["workloads"], "benchmark_workload")
    expected_digest = next(
        x["digest"] for x in exp["spec"]["workloads"] if x["id"] == workload["id"]
    )
    if digest(workload["cases"]) != expected_digest:
        raise ValueError("Frozen workload changed since planning")
    results = []
    measurement_start = measurement_end = None
    endpoint = endpoint_process = endpoint_token = None
    if condition["harnesses"] == "agent-readonly":
        import os
        import secrets
        import subprocess
        import sys
        from concurrent.futures import ThreadPoolExecutor

        from .runner import stop_child

        endpoint_token = secrets.token_urlsafe(32)
        env = dict(os.environ, LORAFACTORY_ENDPOINT_TOKEN=endpoint_token)
        command = [
            sys.executable,
            "-u",
            "-m",
            "lorafactory.agent_endpoint",
            "--base",
            base["path"],
            "--engine",
            condition["engines"],
        ]
        if adapter:
            command += ["--adapter", adapter["path"]]
        endpoint_process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            env=env,
        )
        # Pipes cannot be passed to socket select() on Windows. Stop the
        # endpoint before joining the reader if the startup deadline expires.
        with ThreadPoolExecutor(max_workers=1) as reader:
            try:
                line = reader.submit(endpoint_process.stdout.readline).result(
                    timeout=15
                )
                endpoint = "http://127.0.0.1:" + str(json.loads(line)["port"])
            except Exception as exc:
                stop_child(endpoint_process)
                raise RuntimeError("Agent inference endpoint failed to start") from exc
    try:
        for index, case in enumerate(workload["cases"]):
            store.progress(
                job_id,
                index / len(workload["cases"]),
                f"Executing case {index + 1}/{len(workload['cases'])}",
            )
            started = perf_counter()
            phase = case.get("phase", "measured")
            if phase == "measured" and measurement_start is None:
                measurement_start = started
            try:
                if endpoint:
                    from .agent_harness import run as run_agent

                    agent = run_agent(
                        endpoint,
                        endpoint_token,
                        case,
                        max_turns=int(case.get("max_turns", 3)),
                        timeout=int(case.get("timeout", 120)),
                    )
                    active_adapter = next(
                        (
                            x.get("active_adapter")
                            for x in agent["trace"]
                            if x.get("active_adapter")
                        ),
                        None,
                    )
                    if adapter and not active_adapter:
                        raise RuntimeError("Adapter activation acknowledgement missing")
                    results.append(
                        {
                            "case_id": case["id"],
                            "phase": phase,
                            "status": agent["status"],
                            "output": agent["output"],
                            "trace": agent["trace"],
                            "reason": agent.get("reason"),
                            "elapsed_seconds": perf_counter() - started,
                        }
                    )
                else:
                    if binding:
                        from .engines import infer

                        output = infer(
                            store,
                            binding,
                            case["prompt"],
                            adapter_id=cell["adapter"],
                            seed=p["seed"],
                            max_new_tokens=int(case.get("max_new_tokens", 16)),
                            timeout=int(case.get("timeout", 120)),
                        )
                    else:
                        output = _inference(
                            base["path"],
                            adapter["path"] if adapter else None,
                            case["prompt"],
                            p["seed"],
                            int(case.get("max_new_tokens", 16)),
                            int(case.get("timeout", 120)),
                            engine_id,
                        )
                    if (adapter and not output.get("active_adapter")) or (
                        binding and output.get("active_adapter") != cell["adapter"]
                    ):
                        raise RuntimeError("Adapter activation acknowledgement missing")
                    if binding and (
                        type(output.get("output_tokens")) is not int
                        or output["output_tokens"] < 0
                    ):
                        raise RuntimeError(
                            "Managed server did not report output token count"
                        )
                    results.append(
                        {
                            "case_id": case["id"],
                            "phase": phase,
                            "status": "succeeded",
                            "output": output["text"],
                            "input_tokens": output.get("input_tokens"),
                            "output_tokens": (
                                output.get("output_tokens")
                                if binding
                                else len(output.get("output_ids", []))
                            ),
                            "elapsed_seconds": perf_counter() - started,
                        }
                    )
            except (TimeoutExpired, httpx.TimeoutException, TimeoutError):
                results.append(
                    {
                        "case_id": case["id"],
                        "phase": phase,
                        "status": "timeout",
                        "elapsed_seconds": perf_counter() - started,
                    }
                )
            if phase == "measured":
                measurement_end = perf_counter()
    finally:
        if endpoint_process:
            stop_child(endpoint_process, timeout=5)
    trial = store.put(
        "benchmark_result",
        {
            "experiment_id": exp["id"],
            "condition_id": cell["condition_id"],
            "adapter": cell["adapter"],
            "repetition": p["repetition"],
            "seed": p["seed"],
            "workload_id": workload["id"],
            "results": results,
            "job_id": job_id,
            "seed_honored": False,
            "seed_note": (
                "Managed server seed handling was not independently verified"
                if binding
                else "Local greedy inference is deterministic and does not use sampling seeds"
            ),
            "training_overlap": cell.get(
                "training_overlap", {"status": "not_applicable", "case_ids": []}
            ),
            "measurement_window_seconds": (measurement_end - measurement_start)
            if measurement_start is not None and measurement_end is not None
            else None,
            **({"engine_binding": binding} if binding else {}),
        },
        id=p["trial_id"],
    )
    rule = {"kind": "exact", "revision": 1}
    measured_cases = [
        case
        for case in workload["cases"]
        if case.get("phase", "measured") == "measured"
    ]
    score = score_results(results, measured_cases, rule)
    if workload.get("mode") == "performance":
        measured = [row for row in results if row["phase"] == "measured"]
        count = sum(row.get("output_tokens", 0) for row in measured)
        window = trial["measurement_window_seconds"]
        score["task_success"] = None
        score["performance"] = {
            "output_tokens": count,
            "window_seconds": window,
            "aggregate_output_tokens_per_second": count / window if window else None,
            "timing_boundary": "serial dispatch through completion, including subprocess startup",
            "first_token_latency": None,
            "missing_reason": "No streaming instrumentation",
        }
    store.put(
        "benchmark_score_pass",
        {
            "trial_id": trial["id"],
            "experiment_id": exp["id"],
            "rule": rule,
            "score": score,
            "primary": True,
        },
        id=digest({"trial": trial["id"], "primary": True}),
    )
    return {"trial_id": trial["id"], "score": score}
