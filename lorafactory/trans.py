"""Reusable learned discriminator and staged synthetic-data transfer.

A logistic bag-of-words classifier is a distinct trained discriminator. It is
intentionally small and its validation quality is reported rather than assumed.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import subprocess
import sys
from pathlib import Path


def tokens(text):
    return set(re.findall(r"\w+|[^\w\s]", text.lower(), re.UNICODE))


def fingerprint(text):
    return hashlib.sha256(" ".join(text.lower().split()).encode()).hexdigest()


def score(model, text):
    z = model["bias"] + sum(model["weights"].get(t, 0.0) for t in tokens(text))
    return 1 / (1 + math.exp(-max(-30, min(30, z))))


def train_discriminator(real, synthetic, seed=42):
    if len(real) < 2 or len(synthetic) < 2:
        raise ValueError(
            "Discriminator training requires at least two real and two synthetic inputs"
        )
    rng = random.Random(seed)
    real, synthetic = list(real), list(synthetic)
    rng.shuffle(real)
    rng.shuffle(synthetic)
    train = [(x, 1) for x in real[1:]] + [(x, 0) for x in synthetic[1:]]
    validation = [(real[0], 1), (synthetic[0], 0)]
    model = {"algorithm": "logistic_bag_of_words_v1", "weights": {}, "bias": 0.0}
    for _ in range(80):
        rng.shuffle(train)
        for text, label in train:
            error = label - score(model, text)
            model["bias"] += 0.08 * error
            for token in tokens(text):
                model["weights"][token] = (
                    model["weights"].get(token, 0.0) + 0.08 * error
                )
    evidence = {
        "training_real": len(real) - 1,
        "training_synthetic": len(synthetic) - 1,
        "validation_count": len(validation),
        "validation_accuracy": sum(
            (score(model, text) >= 0.5) == bool(label) for text, label in validation
        )
        / len(validation),
        "decisions": [
            {"expected": label, "probability": score(model, text)}
            for text, label in validation
        ],
    }
    return model, evidence


def model_call(stage_dir, name, config):
    stage_dir.mkdir(parents=True, exist_ok=True)
    config_path = stage_dir / f"{name}.config.json"
    config_path.write_text(json.dumps(config, sort_keys=True), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "lorafactory.trans_cli", "--config", str(config_path)],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    (stage_dir / f"{name}.log").write_text(result.stderr, encoding="utf-8")
    if result.returncode:
        raise ValueError(f"{name} failed; see {stage_dir / (name + '.log')}")
    return json.loads(result.stdout.strip().splitlines()[-1])


def generate_prompts(demos, count):
    prefix = "\n".join(
        f"Input: {x['prompt']}\nOutput: {x['completion']}" for x in demos
    )
    return [prefix + "\nInput:" for _ in range(count)]


def prepare_kit(stage_dir, source_path, adapter_path, data, settings):
    demos = data[: int(settings.get("demonstrations", 5))]
    real = [row["prompt"] for row in data]
    count = int(settings.get("synthetic_count", max(8, len(real))))
    if count < 2 or count > 10000:
        raise ValueError("synthetic_count must be between 2 and 10000")
    generated = model_call(
        stage_dir,
        "discriminator-generation",
        {
            "base": source_path,
            "adapter": adapter_path,
            "prompts": generate_prompts(demos, count),
            "seed": int(settings.get("seed", 42)),
            "max_new_tokens": int(settings.get("max_new_tokens", 8)),
            "sample": True,
        },
    )
    synthetic = [x["text"] for x in generated["outputs"] if x["text"]]
    model, evidence = train_discriminator(
        real, synthetic, int(settings.get("seed", 42))
    )
    return {
        "demonstrations": demos,
        "discriminator": model,
        "validation": evidence,
        "decision_rule": {
            "threshold": 0.5,
            "meaning": "probability of task membership",
        },
        "seed": int(settings.get("seed", 42)),
        "generated_count": count,
        "synthetic_count": len(synthetic),
        "synthetic_inputs": synthetic,
    }


def generate(stage_dir, generator_path, kit, settings, forbidden):
    desired = int(settings.get("desired", 10))
    budget = int(settings.get("budget", 100))
    if desired <= 0 or budget < desired or budget > 10000:
        raise ValueError("Budget must be at least the desired count and at most 10000")
    threshold = float(settings.get("threshold", kit["decision_rule"]["threshold"]))
    if not 0 < threshold <= 1:
        raise ValueError("Discriminator threshold must be greater than 0 and at most 1")
    generated = model_call(
        stage_dir,
        "generate",
        {
            "base": generator_path,
            "prompts": generate_prompts(kit["demonstrations"], budget),
            "seed": int(settings.get("seed", 42)),
            "max_new_tokens": int(settings.get("max_new_tokens", 8)),
            "sample": True,
        },
    )
    seen, records, accepted = set(), [], []
    for output in generated["outputs"]:
        text = output["text"]
        key = fingerprint(text)
        probability = score(kit["discriminator"], text) if text else None
        reason = None
        if not text:
            reason = "empty"
        elif key in forbidden:
            reason = "overlap"
        elif key in seen:
            reason = "duplicate"
        elif probability < threshold:
            reason = "discriminator_rejected"
        elif len(accepted) >= desired:
            reason = "quota_reached"
        else:
            accepted.append(text)
        if text:
            seen.add(key)
        records.append(
            {
                "text": text,
                "probability": probability,
                "reason": reason,
                "tokens": output["tokens"],
            }
        )
    return {
        "records": records,
        "accepted": accepted,
        "desired": desired,
        "budget": budget,
        "shortfall": max(0, desired - len(accepted)),
        "threshold": threshold,
    }


def label(stage_dir, source_path, adapter_path, inputs, settings):
    result = model_call(
        stage_dir,
        "teacher",
        {
            "base": source_path,
            "adapter": adapter_path,
            "prompts": inputs,
            "seed": int(settings.get("seed", 42)),
            "max_new_tokens": int(settings.get("teacher_max_new_tokens", 16)),
            "sample": False,
        },
    )
    rows, rejected, truncated = [], [], []
    for prompt, output in zip(inputs, result["outputs"]):
        if output.get("truncated"):
            truncated.append({"prompt": prompt, "completion": output["text"]})
        if not output["text"]:
            rejected.append({"prompt": prompt, "reason": "empty teacher completion"})
        elif output.get("truncated") and not settings.get(
            "allow_truncated_teacher", False
        ):
            rejected.append(
                {
                    "prompt": prompt,
                    "reason": "teacher completion reached its token limit",
                }
            )
        else:
            rows.append(
                {
                    "prompt": prompt,
                    "completion": output["text"],
                    "teacher_truncated": bool(output.get("truncated")),
                }
            )
    return {
        "rows": rows,
        "rejected": rejected,
        "truncated": truncated,
        "allow_truncated_teacher": bool(settings.get("allow_truncated_teacher", False)),
        "teacher_adapter": result["active_adapter"],
    }


def _resolve(store, asset_id, digest=None):
    from .factory import _resolve as resolve

    return resolve(store, asset_id, digest)


def _hash(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def _asset(store, asset_id, kind):
    asset, path = _resolve(store, asset_id)
    if asset["kind"] != kind:
        raise ValueError(f"{asset_id} is not a {kind}")
    return {"id": asset["id"], "digest": asset["manifest_digest"]}, str(path)


def prepare_preview(store, p):
    if p.get("authorised_retention") is not True:
        raise ValueError("Confirm that demonstration retention and use are authorised")
    data = store.get(p["data_id"], "prepared_data")
    if len(data["train"]) < 2:
        raise ValueError(
            "At least two real training inputs are required to train a discriminator"
        )
    source, _ = _asset(store, p["source_base_id"], "model")
    adapter, _ = _asset(store, p["source_adapter_id"], "adapter")
    from .catalog import Catalog

    catalogue = Catalog(store)
    source_record, adapter_record = (
        catalogue.get_asset(source["id"]),
        catalogue.get_asset(adapter["id"]),
    )
    metadata = adapter_record["metadata"]
    declared = metadata.get("declared_base")
    known_base = metadata.get("target_base_id") or metadata.get("target_base")
    if known_base and known_base != source["id"]:
        raise ValueError("Source adapter lineage identifies a different base")
    if not known_base and (
        not declared
        or Path(declared).resolve() != Path(source_record["source"]).resolve()
    ):
        raise ValueError(
            "Source adapter base lineage is unknown or differs from the selected teacher base"
        )
    settings = p.get("settings") or {}
    count = int(settings.get("demonstrations", min(5, len(data["train"]))))
    if not 1 <= count <= min(5, len(data["train"])):
        raise ValueError(
            "Choose one to five demonstrations within available training examples"
        )
    plan = {
        "data_id": data["id"],
        "data_digest": data["digest"],
        "source": source,
        "adapter": adapter,
        "settings": settings,
        "authorised_retention": True,
    }
    plan["digest"] = _hash(plan)
    return plan


def transfer_preview(store, p):
    kit = store.get(p["kit_id"], "transfer_kit")
    if (
        kit.get("status") != "verified"
        or kit.get("discriminator", {}).get("algorithm") != "logistic_bag_of_words_v1"
    ):
        raise ValueError("A verified trained task discriminator is required")
    source, _ = _asset(store, kit["source"]["id"], "model")
    adapter, _ = _asset(store, kit["adapter"]["id"], "adapter")
    if source != kit["source"] or adapter != kit["adapter"]:
        raise ValueError("Source teacher changed since kit preparation")
    settings = p.get("settings") or {}
    desired, budget = int(settings.get("desired", 10)), int(settings.get("budget", 100))
    if desired <= 0 or budget < desired or budget > 10000:
        raise ValueError("Budget must be at least the desired count and at most 10000")
    threshold = float(settings.get("threshold", kit["decision_rule"]["threshold"]))
    if not math.isfinite(threshold) or not 0 < threshold <= 1:
        raise ValueError("Discriminator threshold must be greater than 0 and at most 1")
    from .presets import compile_preset, inspect_target, native_options, resolve_trainer

    preset = compile_preset(p.get("preset") or {})
    if preset["selection"] != "final":
        raise ValueError(
            "Trans-LoRA has no validation split. Select the final checkpoint."
        )
    runtime_reasons = []
    runtime = resolve_trainer(store, preset, runtime_reasons)
    targets = []
    for target_id in p.get("target_ids") or []:
        target, target_path = _asset(store, target_id, "model")
        reasons = runtime_reasons.copy()
        estimates = inspect_target(Path(target_path), preset, reasons)
        if reasons:
            raise ValueError(
                "Target training preset is incompatible: " + "; ".join(reasons)
            )
        generator, _ = _asset(store, p.get("generator_id") or target_id, "model")
        targets.append(
            {"target": target, "generator": generator, "estimates": estimates}
        )
    if not targets:
        raise ValueError("Select at least one target base")
    workloads = []
    for workload in store.list("benchmark_workload"):
        cases = workload.get("cases", [])
        workloads.append(
            {
                "id": workload["id"],
                "digest": _hash(cases),
                "prompt_hashes": sorted(
                    {fingerprint(case["prompt"]) for case in cases}
                ),
            }
        )
    workloads.sort(key=lambda item: item["id"])
    plan = {
        "kit_id": kit["id"],
        "kit_digest": kit["digest"],
        "source": source,
        "adapter": adapter,
        "benchmark_workloads": workloads,
        "targets": targets,
        "settings": {
            "desired": desired,
            "budget": budget,
            "seed": int(settings.get("seed", 42)),
            "threshold": threshold,
            "max_new_tokens": int(settings.get("max_new_tokens", 8)),
            "teacher_max_new_tokens": int(settings.get("teacher_max_new_tokens", 16)),
            "allow_truncated_teacher": bool(
                settings.get("allow_truncated_teacher", False)
            ),
        },
        "preset": preset,
        "supplied_preset": p.get("preset") or {},
        "trainer_runtime": runtime,
        "native_options": native_options(preset, False),
        "specialist_id": p.get("specialist_id"),
    }
    plan["digest"] = _hash(plan)
    return plan


ACTIONS = {
    "trans_kit_import_preview": "read",
    "trans_kit_import": "write",
    "trans_kit_export": "read",
    "trans_kit_preview": "read",
    "trans_kit_prepare": "run",
    "trans_kit_job": "run",
    "trans_preview": "read",
    "trans_launch": "run",
    "trans_run": "run",
}


def import_preview(store, p):
    if p.get("authorised_retention") is not True:
        raise ValueError("Confirm that demonstration retention and use are authorised")
    path = Path(p["path"]).expanduser().resolve(strict=True)
    if not path.is_relative_to(Path(store.imports).resolve()) or not path.is_file():
        raise ValueError("Kit file must be inside the local imports directory")
    document = json.loads(path.read_text(encoding="utf-8"))
    if document.get("version") != 1 or not isinstance(document.get("kit"), dict):
        raise ValueError("Kit must use the version 1 transfer-kit format")
    kit = document["kit"]
    model = kit.get("discriminator", {})
    if model.get("algorithm") != "logistic_bag_of_words_v1" or not isinstance(
        model.get("weights"), dict
    ):
        raise ValueError("Unsupported discriminator format")
    values = list(model["weights"].values()) + [model.get("bias")]
    if not all(
        isinstance(v, (float, int)) and not isinstance(v, bool) and math.isfinite(v)
        for v in values
    ):
        raise ValueError("Discriminator has invalid weights")
    if (
        not kit.get("demonstrations")
        or not kit.get("validation")
        or not kit.get("forbidden_hashes")
    ):
        raise ValueError(
            "Kit must include demonstrations, provenance and validation evidence"
        )
    checks = p.get("validation_cases") or []
    if len(checks) < 2 or {x.get("expected") for x in checks} != {0, 1}:
        raise ValueError(
            "Provide independent labelled real and synthetic inputs to validate the imported discriminator"
        )
    decisions = []
    for item in checks:
        if not isinstance(item.get("text"), str) or not item["text"].strip():
            raise ValueError("Validation inputs must be nonempty strings")
        probability = score(model, item["text"])
        decisions.append({"expected": item["expected"], "probability": probability})
    source, _ = _asset(store, p["source_base_id"], "model")
    adapter, _ = _asset(store, p["source_adapter_id"], "adapter")
    if (
        kit.get("source", {}).get("digest") != source["digest"]
        or kit.get("adapter", {}).get("digest") != adapter["digest"]
    ):
        raise ValueError(
            "Imported kit teacher hashes do not match the selected source and adapter"
        )
    plan = {
        "kit": kit,
        "source": source,
        "adapter": adapter,
        "file_digest": hashlib.sha256(path.read_bytes()).hexdigest(),
        "independent_validation": {
            "count": len(decisions),
            "decisions": decisions,
            "accuracy": sum(
                (x["probability"] >= 0.5) == bool(x["expected"]) for x in decisions
            )
            / len(decisions),
        },
        "authorised_retention": True,
    }
    plan["digest"] = _hash(plan)
    return plan


def handle(store, action, p):
    if action == "trans_kit_export":
        kit = store.get(p["kit_id"], "transfer_kit")
        return {
            "version": 1,
            "kit": {k: v for k, v in kit.items() if k not in ("id", "kind", "created")},
        }
    if action == "trans_kit_import_preview":
        return {"plan": import_preview(store, p)}
    if action == "trans_kit_import":
        plan = import_preview(store, p)
        if p.get("expected_digest") != plan["digest"]:
            raise ValueError("Kit inputs changed since preview")
        kit = {
            k: v
            for k, v in plan["kit"].items()
            if k not in ("id", "kind", "created", "digest")
        }
        kit.update(
            {
                "source": plan["source"],
                "adapter": plan["adapter"],
                "status": "verified",
                "origin": "imported",
                "independent_validation": plan["independent_validation"],
                "authorised_retention": True,
            }
        )
        kit["digest"] = _hash(kit)
        return {"kit": store.put("transfer_kit", kit)}
    if action == "trans_kit_preview":
        return {"plan": prepare_preview(store, p)}
    if action == "trans_kit_prepare":
        plan = prepare_preview(store, p)
        if p.get("expected_digest") != plan["digest"]:
            raise ValueError("Kit preparation inputs changed since preview")
        return {"job": store.enqueue("trans_kit_job", {"plan": plan})}
    if action == "trans_preview":
        return {"plan": transfer_preview(store, p)}
    if action == "trans_launch":
        plan = transfer_preview(store, p)
        if p.get("expected_digest") != plan["digest"]:
            raise ValueError("Transfer inputs changed since preview")
        return {
            "jobs": [
                store.enqueue("trans_run", {"plan": plan, "target": target})
                for target in plan["targets"]
            ],
            "plan": plan,
        }
    raise ValueError(f"Unknown Trans-LoRA action: {action}")


def _cached(stage_dir, name, inputs, compute):
    path = stage_dir / f"{name}.json"
    digest = _hash({"stage_revision": 2, "inputs": inputs})
    if path.is_file():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing.get("inputs_digest") == digest and _hash(
            existing["result"]
        ) == existing.get("result_digest"):
            return existing["result"]
    result = compute()
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(
            {"inputs_digest": digest, "result_digest": _hash(result), "result": result},
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    temporary.replace(path)
    return result


def execute(store, action, p, job_id):
    from .catalog import Catalog

    plan = p["plan"]
    stage = store.root / "transfers" / job_id
    stage.mkdir(parents=True, exist_ok=True)
    _, source = _resolve(store, plan["source"]["id"], plan["source"]["digest"])
    _, adapter = _resolve(store, plan["adapter"]["id"], plan["adapter"]["digest"])
    if action == "trans_kit_job":
        data = store.get(plan["data_id"], "prepared_data")
        if data["digest"] != plan["data_digest"]:
            raise ValueError("Prepared source data changed after preview")
        store.progress(
            job_id,
            0.1,
            "Generating negative task inputs and training the discriminator",
        )
        prepared = _cached(
            stage,
            "kit",
            plan,
            lambda: prepare_kit(
                stage, str(source), str(adapter), data["train"], plan["settings"]
            ),
        )
        payload = {
            **prepared,
            "status": "verified",
            "source": plan["source"],
            "adapter": plan["adapter"],
            "data_id": data["id"],
            "data_digest": data["digest"],
            "authorised_retention": True,
            "forbidden_hashes": [
                fingerprint(x["prompt"]) for x in data["train"] + data["validation"]
            ],
            "preparation_job_id": job_id,
            "settings": plan["settings"],
        }
        payload["digest"] = _hash(payload)
        kit = store.put("transfer_kit", payload)
        store.progress(job_id, 1, "Transfer kit prepared with a trained discriminator")
        return {"kit": kit}
    if action != "trans_run":
        raise ValueError(f"Unknown transfer job: {action}")
    kit = store.get(plan["kit_id"], "transfer_kit")
    if kit["digest"] != plan["kit_digest"] or kit.get("status") != "verified":
        raise ValueError("The trained discriminator kit is unavailable or changed")
    target = p["target"]
    _, target_path = _resolve(store, target["target"]["id"], target["target"]["digest"])
    _, generator_path = _resolve(
        store, target["generator"]["id"], target["generator"]["digest"]
    )
    if p.get("recovery"):
        # A fresh target-training job must reuse the reviewed teacher rows.
        parent = store.root / "transfers" / p["recovery"]["parent"]
        for name in ("generated", "labelled"):
            (stage / f"{name}.json").write_bytes((parent / f"{name}.json").read_bytes())
    settings = plan["settings"]
    forbidden = set(kit["forbidden_hashes"])
    for workload in plan["benchmark_workloads"]:
        current = store.get(workload["id"], "benchmark_workload")
        if _hash(current.get("cases", [])) != workload["digest"]:
            raise ValueError("Frozen benchmark workload changed before transfer")
        forbidden.update(workload["prompt_hashes"])
    store.progress(job_id, 0.05, "Generating and filtering candidate task inputs")
    generated = _cached(
        stage,
        "generated",
        {"plan": plan, "target": target},
        lambda: generate(stage, str(generator_path), kit, settings, forbidden),
    )
    generation_stage = store.put(
        "transfer_stage",
        {
            "job_id": job_id,
            "stage": "generation_and_filtering",
            "plan_digest": plan["digest"],
            "artifact_digest": _hash(generated),
            "artifact_path": str(stage / "generated.json"),
            "generated": len(generated["records"]),
            "accepted": len(generated["accepted"]),
            "shortfall": generated["shortfall"],
            "overlap_rejections": sum(
                x["reason"] == "overlap" for x in generated["records"]
            ),
        },
        id=_hash({"job_id": job_id, "stage": "generation_and_filtering"}),
    )
    if generated["shortfall"]:
        from .store import PauseJob

        raise PauseJob(
            f"Generation budget exhausted with shortfall {generated['shortfall']}; verified candidates retained at {stage / 'generated.json'}"
        )
    store.progress(
        job_id, 0.4, "Labelling accepted inputs with the source adapter teacher"
    )
    labelled = _cached(
        stage,
        "labelled",
        {"plan": plan, "accepted": generated["accepted"]},
        lambda: label(
            stage, str(source), str(adapter), generated["accepted"], settings
        ),
    )
    label_stage = store.put(
        "transfer_stage",
        {
            "job_id": job_id,
            "stage": "teacher_labelling",
            "plan_digest": plan["digest"],
            "artifact_digest": _hash(labelled),
            "artifact_path": str(stage / "labelled.json"),
            "labelled": len(labelled["rows"]),
            "truncated": len(labelled["truncated"]),
            "rejected": len(labelled["rejected"]),
        },
        id=_hash({"job_id": job_id, "stage": "teacher_labelling"}),
    )
    if len(labelled["rows"]) < generated["desired"]:
        raise ValueError(
            f"Teacher returned {len(labelled['rows'])} usable answers of {generated['desired']} required; stage retained at {stage / 'labelled.json'}"
        )
    derived_payload = {
        "rows": labelled["rows"],
        "source_base": plan["source"],
        "source_adapter": plan["adapter"],
        "target_base": target["target"],
        "generator": target["generator"],
        "kit_id": kit["id"],
        "kit_digest": kit["digest"],
        "generation_stage_id": generation_stage["id"],
        "label_stage_id": label_stage["id"],
        "plan_digest": plan["digest"],
    }
    derived_payload["digest"] = _hash(derived_payload)
    derived = store.put(
        "derived_dataset",
        derived_payload,
        id=_hash({"job_id": job_id, "stage": "derived_dataset"}),
    )
    from .factory import trainer_metadata
    from .recovery import supervise

    output = stage / f"attempt-{store.job(job_id)['attempt']}" / "adapter"
    output.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "base": str(target_path),
        "output": str(output),
        "rows": labelled["rows"],
        "validation": [],
        "preset": plan["preset"],
        "base_digest": target["target"]["digest"],
        "plan_digest": plan["digest"],
        "trainer_runtime": plan.get("trainer_runtime"),
        "native_options": plan.get("native_options"),
        "verifier_versions": target.get("estimates", {}).get("runtime"),
        "recovery": p.get("recovery"),
    }
    training = supervise(store, job_id, config, start=0.65)
    metadata = {
        **trainer_metadata(plan, training),
        "production_method": "trans_lora",
        "training_method": "direct_sft",
        "recovery": p.get("recovery"),
        "target_base": target["target"]["id"],
        "target_base_id": target["target"]["id"],
        "target_base_digest": target["target"]["digest"],
        "source_base_id": plan["source"]["id"],
        "source_adapter_id": plan["adapter"]["id"],
        "transfer_kit_id": kit["id"],
        "specialist_id": plan["specialist_id"],
        "training_job_id": job_id,
        "plan_digest": plan["digest"],
        "derived_dataset_id": derived["id"],
        "derived_dataset_digest": derived["digest"],
        "generation_stage_id": generation_stage["id"],
        "label_stage_id": label_stage["id"],
        "generated": len(generated["records"]),
        "accepted": len(generated["accepted"]),
        "teacher_labelled": len(labelled["rows"]),
        "truncated_teacher": len(labelled["truncated"]),
        "allow_truncated_teacher": labelled["allow_truncated_teacher"],
    }
    asset = Catalog(store).import_local(str(output), "adapter", metadata=metadata)
    training_stage = store.put(
        "transfer_stage",
        {
            "job_id": job_id,
            "stage": "target_training",
            "plan_digest": plan["digest"],
            "derived_dataset_id": derived["id"],
            "derived_dataset_digest": derived["digest"],
            "target_asset_id": asset["id"],
            "training_result": training,
        },
        id=_hash({"job_id": job_id, "stage": "target_training"}),
    )
    store.progress(job_id, 1, "Transfer complete and adapter registered")
    return {
        "asset": asset,
        "training": training,
        "derived_dataset_id": derived["id"],
        "stage_ids": [generation_stage["id"], label_stage["id"], training_stage["id"]],
        "generated": len(generated["records"]),
        "accepted": len(generated["accepted"]),
        "labelled": len(labelled["rows"]),
        "truncated_teacher": len(labelled["truncated"]),
        "stage_dir": str(stage),
    }
