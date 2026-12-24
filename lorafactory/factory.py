"""Preparation, specialist definitions and explicitly frozen production plans."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import subprocess
import sys
from pathlib import Path

from .catalog import Catalog, manifest

ACTIONS = {
    "data_inspect": "read",
    "data_prepare": "write",
    "mix_create": "write",
    "specialist_create": "write",
    "factory_preview": "read",
    "factory_launch": "run",
    "factory_train": "run",
    "transfer_kit_inspect": "read",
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


def _cross_preview(store, p, target_id):
    # Header inspection is CPU-only and does not import Torch.
    from .cross_connector import preview

    if not p.get("source_base_id") or not p.get("source_adapter_id"):
        raise ValueError("Select a source base and source adapter")
    base, base_path = _resolve(store, p["source_base_id"])
    adapter, adapter_path = _resolve(store, p["source_adapter_id"])
    target, target_path = _resolve(store, target_id)
    if (
        base["kind"] != "model"
        or target["kind"] != "model"
        or adapter["kind"] != "adapter"
    ):
        raise ValueError(
            "Cross-LoRA requires source and target models and a source adapter"
        )
    preset = p.get("preset") or {}
    known = adapter["metadata"].get("target_base_id") or adapter["metadata"].get(
        "target_base"
    )
    if known and known != base["id"]:
        raise ValueError("Source adapter belongs to a different base")
    mapping = p.get("cross_mapping") or []
    checked = preview(
        base_path,
        target_path,
        adapter_path,
        mapping,
        preset.get("decomposition_rank"),
        preset.get("export_rank"),
    )
    return {
        "source_base_id": base["id"],
        "source_base_digest": base["manifest_digest"],
        "source_adapter_id": adapter["id"],
        "source_adapter_digest": adapter["manifest_digest"],
        "mapping": mapping,
        "connector": checked,
    }


def _preview(store, p):
    method = p.get("method", "direct_sft")
    if method not in ("direct_sft", "cross_lora", "trans_lora"):
        raise ValueError("Choose direct_sft, cross_lora or trans_lora")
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
    runtime = None
    runtime_reasons = []
    if method == "direct_sft":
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
        cross = None
        target_digest = None
        estimates = {}
        try:
            target, target_path = _resolve(store, target_id)
            target_digest = target["manifest_digest"]
            if target["kind"] != "model":
                reasons.append("Target must be a model")
            elif method == "direct_sft":
                estimates = inspect_target(target_path, preset, reasons)
        except (ValueError, KeyError, OSError, ImportError) as exc:
            reasons.append(f"Target unavailable: {exc}")
        if method == "direct_sft" and p.get("prepare_kit") and mix:
            if p.get("authorised_retention") is not True:
                reasons.append(
                    "Confirm authorised demonstration retention before kit preparation"
                )
            if len(store.get(mix["items"][0]["data_id"], "prepared_data")["train"]) < 2:
                reasons.append(
                    "Kit preparation requires at least two training inputs in the first slice"
                )
        if (
            method == "direct_sft"
            and preset["selection"] == "best_validation"
            and not has_validation
        ):
            reasons.append("Best checkpoint selection requires a validation slice")
        if method == "direct_sft" and not mix:
            reasons.append("A prepared training mix is required")
        if method == "cross_lora":
            try:
                cross = _cross_preview(store, p, target_id)
            except (ValueError, KeyError, ImportError, OSError) as exc:
                reasons.append(f"Cross-LoRA unavailable: {exc}")
        if method == "trans_lora":
            if not p.get("kit_id"):
                reasons.append(
                    "A transfer kit with a trained task discriminator is required; prepare or import a kit"
                )
            else:
                reasons.append("Review the selected kit through trans_preview")
        row = {
            "target_id": target_id,
            "estimates": estimates,
            "target_digest": target_digest,
            "eligible": not reasons,
            "reasons": reasons,
        }
        if method == "cross_lora":
            row["cross"] = cross
        rows.append(row)
    plan = {
        "method": method,
        "specialist_id": p.get("specialist_id"),
        "mix_id": mix_id,
        "mix_digest": mix["digest"] if mix else None,
        "preset": preset,
        "rows": rows,
        "source_adapter_id": p.get("source_adapter_id"),
        "kit_id": p.get("kit_id"),
    }
    if method == "direct_sft":
        plan["trainer_runtime"] = runtime
        plan["native_options"] = native_options(preset, has_validation)
        plan["supplied_preset"] = p.get("preset") or {}
    if method == "cross_lora":
        plan.update(
            source_base_id=p.get("source_base_id"),
            cross_mapping=p.get("cross_mapping") or [],
        )
    if method == "direct_sft" and p.get("prepare_kit") and mix:
        plan["kit_preparation"] = {
            "data_id": mix["items"][0]["data_id"],
            "authorised_retention": p.get("authorised_retention") is True,
            "settings": p.get("kit_settings", {}),
        }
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
    if (
        action in ("factory_preview", "factory_launch")
        and p.get("method") == "trans_lora"
        and p.get("kit_id")
    ):
        from . import trans

        return trans.handle(
            store, "trans_preview" if action == "factory_preview" else "trans_launch", p
        )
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
    if action == "transfer_kit_inspect":
        if not p.get("kit_id"):
            return {
                "ready": False,
                "reasons": [
                    "A trained task discriminator and authorised demonstrations are required"
                ],
            }
        kit = store.get(p["kit_id"], "transfer_kit")
        reasons = []
        if (
            not kit.get("authorised_retention")
            or kit.get("status") != "verified"
            or kit.get("discriminator", {}).get("algorithm")
            != "logistic_bag_of_words_v1"
        ):
            reasons.append("An authorised kit with a trained discriminator is required")
        for role in ("source", "adapter"):
            try:
                _resolve(store, kit[role]["id"], kit[role]["digest"])
            except (KeyError, ValueError, OSError) as exc:
                reasons.append(f"Teacher {role} unavailable: {exc}")
        return {"kit": kit, "ready": not reasons, "reasons": reasons}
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
    plan, target = p["plan"], p["target"]
    if plan["method"] == "cross_lora" and target["eligible"]:
        return _cross_execute(store, plan, target, job_id)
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
    result = {"asset": asset, "training": training_result}
    if plan.get("kit_preparation"):
        # This independent job can fail without invalidating the trained adapter.
        inputs = {
            **plan["kit_preparation"],
            "source_base_id": target["target_id"],
            "source_adapter_id": asset["id"],
        }
        try:
            from .access import actor

            review = store.call("trans_kit_preview", inputs)["plan"]
            if actor().startswith("remote:"):
                # The centre owns the approval decision. This worker only
                # resolves the preparation plan until the adapter is released.
                result["kit_plan_digest"] = review["digest"]
            else:
                result["kit_job_id"] = store.call(
                    "trans_kit_prepare", dict(inputs, expected_digest=review["digest"])
                )["job"]["id"]
        except (ValueError, KeyError, OSError) as exc:
            result["kit_preparation_error"] = str(exc)
    return result


def _cross_execute(store, plan, target, job_id):
    cross = target["cross"]
    _, base = _resolve(store, cross["source_base_id"], cross["source_base_digest"])
    _, adapter = _resolve(
        store, cross["source_adapter_id"], cross["source_adapter_digest"]
    )
    _, target_base = _resolve(store, target["target_id"], target["target_digest"])
    output = (
        store.root
        / "projection"
        / job_id
        / f"attempt-{store.job(job_id)['attempt']}"
        / "adapter"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "source_base": str(base),
        "target_base": str(target_base),
        "adapter": str(adapter),
        "mappings": cross["mapping"],
        "cache": str(store.root / "decompositions"),
        "decomposition_rank": plan["preset"]["decomposition_rank"],
        "export_rank": plan["preset"]["export_rank"],
        "output": str(output),
    }
    config_path = output.parent / "projection.json"
    config_path.write_text(_canonical(config), encoding="utf-8")
    store.progress(job_id, 0.05, "Starting isolated Cross-LoRA projection")
    process = subprocess.run(
        [
            sys.executable,
            "-m",
            "lorafactory.cross_connector",
            "execute",
            "--config",
            str(config_path),
        ],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    (output.parent / "projection.log").write_text(process.stdout, encoding="utf-8")
    if process.returncode:
        raise ValueError(
            f"Projection failed with exit code {process.returncode}. See {output.parent / 'projection.log'}"
        )
    try:
        result = json.loads(process.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise ValueError("Projection returned no valid result") from exc
    metadata = {
        "production_method": "cross_lora",
        "target_base": target["target_id"],
        "target_base_id": target["target_id"],
        "target_base_digest": target["target_digest"],
        "source_base_id": cross["source_base_id"],
        "source_base_digest": cross["source_base_digest"],
        "source_adapter_id": cross["source_adapter_id"],
        "source_adapter_digest": cross["source_adapter_digest"],
        "projection_job_id": job_id,
        "plan_digest": plan["digest"],
        "mapping": cross["mapping"],
        "training_checkpoint": None,
    }
    store.progress(job_id, 0.9, "Registering the independently load-checked adapter")
    asset = Catalog(store).import_local(str(output), "adapter", metadata=metadata)
    store.progress(job_id, 1, "Projection complete")
    return {"asset": asset, "projection": result}
