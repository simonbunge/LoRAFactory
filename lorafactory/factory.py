"""Preparation, specialist definitions and explicitly frozen production plans."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
from pathlib import Path

from . import retirement
from .catalog import Catalog, manifest

ACTIONS = {
    "data_inspect": "read",
    "data_prepare": "write",
    "mix_create": "write",
    "specialist_create": "write",
    "factory_preview": "read",
    "factory_launch": "run",
    "factory_train": "run",
}


def _canonical(value):
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def _digest(value):
    return hashlib.sha256(_canonical(value).encode()).hexdigest()


def _resolve(store, asset_id, digest=None):
    catalog = Catalog(store)
    asset = catalog.get_asset(asset_id)
    if digest and asset["manifest_digest"] != digest:
        raise ValueError("Pinned asset digest does not match the catalogue")
    for replica in asset["replicas"]:
        if replica["status"] != "verified":
            continue
        path = Path(replica["path"])
        try:
            if manifest(path)["digest"] == asset["manifest_digest"]:
                return asset, path
        except (OSError, ValueError):
            pass
    raise ValueError("Pinned asset has no verified available replica")


def _dataset_file(path):
    if path.is_file():
        return path
    files = [
        f
        for f in path.iterdir()
        if f.is_file() and f.suffix.lower() in (".jsonl", ".json", ".csv", ".parquet")
    ]
    if len(files) != 1:
        raise ValueError(
            "Dataset must contain exactly one supported file; select a single dataset file"
        )
    return files[0]


def _read_rows(path):
    ext = path.suffix.lower()
    if ext == ".jsonl":
        rows = []
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON on line {number}: {exc.msg}"
                    ) from exc
        return rows
    if ext == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list):
            raise ValueError("JSON dataset must be an array")
        return rows
    if ext == ".csv":
        with path.open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))
    if ext == ".parquet":
        try:
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ValueError("Parquet requires the optional ML dependencies") from exc
        return pq.read_table(path).to_pylist()
    raise ValueError("Supported dataset formats are JSONL, JSON, CSV and Parquet")


def _map_row(row, mapping):
    if not isinstance(row, dict):
        raise ValueError("row is not an object")
    if mapping.get("messages"):
        messages = row.get(mapping["messages"])
        if not isinstance(messages, list) or not messages:
            raise ValueError("messages must be a nonempty list")
        if any(
            not isinstance(m, dict)
            or m.get("role") not in ("system", "user", "assistant")
            or not isinstance(m.get("content"), str)
            for m in messages
        ):
            raise ValueError("unsupported role or invalid message content")
        if messages[-1]["role"] != "assistant":
            raise ValueError("last message must be an assistant response")
        prompt = (
            "\n".join(f"{m['role']}: {m['content']}" for m in messages[:-1])
            + "\nassistant: "
        )
        completion = messages[-1]["content"]
    else:
        prompt_field = mapping.get("prompt", "prompt")
        completion_field = mapping.get("completion", "completion")
        prompt, completion = row.get(prompt_field), row.get(completion_field)
        if mapping.get("input") and row.get(mapping["input"]):
            prompt = str(prompt or "") + "\n" + str(row[mapping["input"]])
        if not isinstance(prompt, str) or not isinstance(completion, str):
            raise ValueError("prompt and completion must be strings")
    if not prompt.strip() or not completion.strip():
        raise ValueError("prompt and completion must be nonempty")
    return {"prompt": prompt, "completion": completion}


def _inspect(store, p):
    asset, path = _resolve(store, p["dataset_id"])
    if asset["kind"] != "dataset":
        raise ValueError("Selected asset is not a dataset")
    if p.get("file"):
        source = (path / p["file"]).resolve()
        if not source.is_relative_to(path) or not source.is_file():
            raise ValueError("Select a file from this dataset")
    else:
        source = _dataset_file(path)
    source_rows = _read_rows(source)
    mapping = p.get("mapping") or {}
    rows, rejected = [], []
    for index, row in enumerate(source_rows):
        try:
            mapped = _map_row(row, mapping)
            mapped["source_row"] = index
            mapped["hash"] = _digest(
                {
                    "prompt": mapped["prompt"].strip(),
                    "completion": mapped["completion"].strip(),
                }
            )
            group_field = p.get("group_field")
            mapped["group"] = (
                str(row.get(group_field))
                if group_field and row.get(group_field) is not None
                else None
            )
            rows.append(mapped)
        except ValueError as exc:
            rejected.append({"row": index, "reason": str(exc)})
    return {
        "dataset_id": asset["id"],
        "dataset_digest": asset["manifest_digest"],
        "mapping": mapping,
        "file": source.name,
        "nulls": {
            k: sum(row.get(k) is None for row in source_rows if isinstance(row, dict))
            for k in sorted(
                {k for row in source_rows if isinstance(row, dict) for k in row}
            )
        },
        "lengths_chars": sorted(len(r["prompt"]) + len(r["completion"]) for r in rows),
        "row_count": len(source_rows),
        "valid_count": len(rows),
        "rows": rows,
        "rejected": rejected,
        "columns": sorted(
            {k for row in source_rows if isinstance(row, dict) for k in row}
        ),
        "group_field": p.get("group_field"),
    }


def _prepare(store, p):
    inspected = _inspect(store, p)
    if p.get("expected_digest") != _digest(inspected):
        raise ValueError("Dataset or mapping changed since inspection")
    if inspected["rejected"] and not p.get("drop_invalid", False):
        raise ValueError("Invalid rows require an explicit drop_invalid choice")
    rows = inspected["rows"]
    if not rows:
        raise ValueError("Prepared dataset has no valid rows")
    if p.get("deduplicate"):
        seen, unique = set(), []
        for row in rows:
            if row["hash"] not in seen:
                unique.append(row)
                seen.add(row["hash"])
        rows = unique
    fraction = float(p.get("validation_fraction", 0))
    if not 0 <= fraction < 1:
        raise ValueError("validation_fraction must be at least zero and less than one")
    groups = {}
    for row in rows:
        groups.setdefault(row["group"] or row["hash"], []).append(row)
    keys = sorted(groups)
    random.Random(int(p.get("seed", 42))).shuffle(keys)
    n_validation = round(len(keys) * fraction)
    validation_keys = set(keys[:n_validation])
    train = [
        row for row in rows if (row["group"] or row["hash"]) not in validation_keys
    ]
    validation = [
        row for row in rows if (row["group"] or row["hash"]) in validation_keys
    ]
    if not train:
        raise ValueError("Split has no training examples")
    data = {
        "name": p.get("name") or "Prepared data",
        "dataset_id": inspected["dataset_id"],
        "dataset_digest": inspected["dataset_digest"],
        "mapping": inspected["mapping"],
        "seed": int(p.get("seed", 42)),
        "train": train,
        "validation": validation,
        "rejected": inspected["rejected"],
        "preprocessing_version": 1,
    }
    data["digest"] = _digest(data)
    return store.put("prepared_data", data)


def _mix(store, p):
    items = p.get("items") or []
    if not items:
        raise ValueError("At least one prepared data slice is required")
    entries, total = [], 0.0
    for item in items:
        weight = float(item.get("weight", 1))
        if not math.isfinite(weight) or weight <= 0:
            raise ValueError("Weights must be positive finite numbers")
        data = store.get(item["data_id"], "prepared_data")
        entries.append(
            {"data_id": data["id"], "digest": data["digest"], "weight": weight}
        )
        total += weight
    for entry in entries:
        entry["proportion"] = entry["weight"] / total
    train_hashes, validation_hashes = set(), set()
    for item in entries:
        data = store.get(item["data_id"], "prepared_data")
        train_hashes.update(row["hash"] for row in data["train"])
        validation_hashes.update(row["hash"] for row in data["validation"])
    if train_hashes & validation_hashes:
        raise ValueError("Training and validation examples overlap")
    data = {
        "name": p.get("name") or "Training mix",
        "items": entries,
        "seed": int(p.get("seed", 42)),
        "strategy": "weighted_with_replacement",
        "draws": int(p.get("draws", 100)),
    }
    if data["draws"] <= 0:
        raise ValueError("draws must be positive")
    data["digest"] = _digest(data)
    return store.put("training_mix", data)


def _preview(store, p):
    method = p.get("method", "direct_sft")
    retirement.reject("factory_preview", p)
    if method != "direct_sft":
        raise ValueError("Choose direct_sft")
    targets = p.get("target_ids") or []
    if not targets:
        raise ValueError("Select at least one target base")
    specialist = (
        store.get(p["specialist_id"], "specialist") if p.get("specialist_id") else None
    )
    mix_id = p.get("mix_id") or (specialist or {}).get("mix_id")
    mix = store.get(mix_id, "training_mix") if mix_id else None
    from .presets import compile_preset, inspect_target, native_options, resolve_trainer

    preset = p.get("preset") or {}
    runtime_reasons = []
    preset = compile_preset(preset)
    runtime = resolve_trainer(store, preset, runtime_reasons)
    has_validation = bool(
        mix
        and any(
            store.get(item["data_id"], "prepared_data").get("validation")
            for item in mix["items"]
        )
    )
    rows = []
    for target_id in targets:
        reasons = runtime_reasons.copy()
        target_digest = None
        estimates = {}
        try:
            target, target_path = _resolve(store, target_id)
            target_digest = target["manifest_digest"]
            if target["kind"] != "model":
                reasons.append("Target must be a model")
            else:
                estimates = inspect_target(target_path, preset, reasons)
        except (ValueError, KeyError, OSError, ImportError) as exc:
            reasons.append(f"Target unavailable: {exc}")
        if preset["selection"] == "best_validation" and not has_validation:
            reasons.append("Best checkpoint selection requires a validation slice")
        if not mix:
            reasons.append("A prepared training mix is required")
        row = {
            "target_id": target_id,
            "estimates": estimates,
            "target_digest": target_digest,
            "eligible": not reasons,
            "reasons": reasons,
        }
        rows.append(row)
    plan = {
        "method": method,
        "specialist_id": p.get("specialist_id"),
        "mix_id": mix_id,
        "mix_digest": mix["digest"] if mix else None,
        "preset": preset,
        "rows": rows,
        # Keep the 0.5.0 digest of an ordinary reviewed SFT plan stable.
        "source_adapter_id": None,
        "kit_id": None,
    }
    plan["trainer_runtime"] = runtime
    plan["native_options"] = native_options(preset, has_validation)
    plan["supplied_preset"] = p.get("preset") or {}
    plan["digest"] = _digest(plan)
    return plan


def _expand_plans(store, p):
    if p.get("method", "direct_sft") != "direct_sft":
        if p.get("seeds") or p.get("variations"):
            raise ValueError("Variations are only available for direct SFT")
        return [_preview(store, p)]
    variations = p.get("variations", [{}])
    seeds = p.get("seeds", [None])
    if (
        not isinstance(variations, list)
        or not isinstance(seeds, list)
        or not variations
        or not seeds
    ):
        raise ValueError("Provide nonempty preset and seed lists")
    if len(variations) * len(seeds) * len(p.get("target_ids", [])) > 1000:
        raise ValueError("Batch exceeds 1000 jobs")
    result = []
    for variation in variations:
        if not isinstance(variation, dict):
            raise ValueError("Each variation must be a preset object")
        for seed in seeds:
            preset = {**(p.get("preset") or {}), **variation}
            if seed is not None:
                preset["seed"] = seed
            result.append(_preview(store, {**p, "preset": preset}))
    return result


def handle(store, action, p):
    if action == "data_inspect":
        result = _inspect(store, p)
        return {"inspection": result, "digest": _digest(result)}
    if action == "data_prepare":
        return {"data": _prepare(store, p)}
    if action == "mix_create":
        return {"mix": _mix(store, p)}
    if action == "specialist_create":
        if p.get("mix_id"):
            store.get(p["mix_id"], "training_mix")
        return {
            "specialist": store.put(
                "specialist",
                {
                    "name": p.get("name") or "Specialist",
                    "objective": p.get("objective", ""),
                    "mix_id": p.get("mix_id"),
                    "source_adapter_id": p.get("source_adapter_id"),
                    "default_method": "direct_sft",
                },
            )
        }
    if action in ("factory_preview", "factory_launch"):
        plans = _expand_plans(store, p)
        plan = (
            plans[0]
            if len(plans) == 1
            else {
                "method": "direct_sft",
                "variations": plans,
                "digest": _digest(plans),
                "rows": [
                    {**row, "variation": n, "preset": sub["preset"]}
                    for n, sub in enumerate(plans)
                    for row in sub["rows"]
                ],
            }
        )
        if action == "factory_preview":
            return {"plan": plan}
        if plan["digest"] != p.get("expected_digest"):
            raise ValueError("Plan changed since preview")
        if not any(row["eligible"] for row in plan["rows"]):
            raise ValueError("No eligible combinations to launch")
        batch = store.put(
            "factory_batch",
            {"digest": plan["digest"], "method": plan["method"], "plans": plans},
        )
        jobs = []
        for sub in plans:
            for row in sub["rows"]:
                if row["eligible"]:
                    jobs.append(
                        store.enqueue(
                            "factory_train",
                            {"plan": sub, "target": row, "batch_id": batch["id"]},
                        )
                    )
        return {"jobs": jobs, "plan": plan, "batch_id": batch["id"]}
    raise ValueError(f"Unknown factory action: {action}")


def trainer_metadata(plan, result):
    preset = plan["preset"]
    runtime = plan.get("trainer_runtime") or {}
    return {
        "trainer": preset.get("trainer", "cpu_reference"),
        "trainer_installation_id": runtime.get("id"),
        "trainer_version": runtime.get("versions", {}).get("unsloth"),
        "trainer_fingerprint": runtime.get("fingerprint"),
        "training_device": preset["device"],
        "training_precision": preset["dtype"],
        "training_quantization": preset["quantization"],
        "adapter_format": "peft",
        "selected_step": result.get("selected_step", result["steps"]),
    }


def execute(store, action, p, job_id):
    if action != "factory_train":
        raise ValueError(f"Unknown factory job: {action}")
    retirement.reject("factory_train", p)
    plan, target = p["plan"], p["target"]
    if plan["method"] != "direct_sft" or not target["eligible"]:
        raise ValueError("Only eligible direct SFT plans can be executed")
    _, base_path = _resolve(store, target["target_id"], target["target_digest"])
    mix = store.get(plan["mix_id"], "training_mix")
    if mix["digest"] != plan["mix_digest"]:
        raise ValueError("Training mix changed after planning")
    slices, validation = [], []
    for entry in mix["items"]:
        data = store.get(entry["data_id"], "prepared_data")
        if data["digest"] != entry["digest"]:
            raise ValueError("Prepared data changed after planning")
        slices.append(data["train"])
        validation.extend(data["validation"])
    rng = random.Random(mix["seed"])
    chosen = rng.choices(
        range(len(slices)), weights=[x["weight"] for x in mix["items"]], k=mix["draws"]
    )
    rows = [rng.choice(slices[index]) for index in chosen]
    output = (
        store.root
        / "training"
        / job_id
        / f"attempt-{store.job(job_id)['attempt']}"
        / "adapter"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "base": str(base_path),
        "output": str(output),
        "rows": rows,
        "preset": plan["preset"],
    }
    from .recovery import supervise

    config.update(
        validation=validation,
        plan_digest=plan["digest"],
        base_digest=target["target_digest"],
        recovery=p.get("recovery"),
        trainer_runtime=plan.get("trainer_runtime"),
        native_options=plan.get("native_options"),
        verifier_versions=target["estimates"].get("runtime"),
    )
    training_result = supervise(store, job_id, config)
    metadata = {
        **trainer_metadata(plan, training_result),
        "production_method": "direct_sft",
        "target_base": target["target_id"],
        "target_base_id": target["target_id"],
        "target_base_digest": target["target_digest"],
        "specialist_id": plan["specialist_id"],
        "training_job_id": job_id,
        "recovery": p.get("recovery"),
        "mix_id": mix["id"],
        "mix_digest": mix["digest"],
        "plan_digest": plan["digest"],
    }
    store.progress(job_id, 0.9, "Registering the independently load-checked adapter")
    asset = Catalog(store).import_local(str(output), "adapter", metadata=metadata)
    store.progress(job_id, 1.0, "Training complete")
    return {"asset": asset, "training": training_result}
