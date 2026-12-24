"""Run the queued Unsloth smoke test on a compatible local accelerator.

The runtime installation is retained in the specified directory and reused on
later runs. Training uses random tiny local models and synthetic examples.
No pretrained model, dataset, or private model cache is accessed.

Use --device to require a specific connector. Auto requires a single compatible
recipe. Only the real device and training probe can verify the installation.
"""

import argparse
import json
import math
import os
import sys
import uuid
from pathlib import Path

if __package__:
    from ._fixture_approvals import review_store_outputs
else:
    from _fixture_approvals import review_store_outputs

from lorafactory.catalog import Catalog
from lorafactory.runner import run_once
from lorafactory.runtimes import TRAINER_PINS, select_trainer_recipe
from lorafactory.store import Store
from lorafactory.unsloth_fixture import check_training, create_llama_fixture


def run_job(store, job_id):
    result = run_once(store)
    if not result or result["id"] != job_id or result["status"] != "succeeded":
        raise RuntimeError(
            f"Job {job_id} failed with {result and result.get('message')}"
        )
    return result["result"]


def runtime(store, recipe):
    """Install or re-probe only the selected recipe, without retrying another backend."""
    existing = [
        item
        for item in store.list("installation")
        if item["status"] == "verified" and item["recipe"]["id"] == recipe["id"]
    ]
    if len(existing) > 1:
        raise ValueError(
            "Multiple matching installations. Use a fresh scratch directory."
        )
    if existing:
        submitted = store.call("runtime_probe", {"id": existing[0]["id"]})
    else:
        params = {"id": recipe["id"]}
        preview = store.call("runtime_preview", params)
        if preview["recipe"] != recipe:
            raise ValueError("Trainer recipe changed before installation")
        submitted = store.call(
            "runtime_install", {**params, "digest": preview["digest"]}
        )
    item = run_job(store, submitted["id"])
    if (
        item["status"] != "verified"
        or item["recipe"] != recipe
        or (existing and item["id"] != existing[0]["id"])
    ):
        raise ValueError("Unexpected or unverified trainer installation")
    probe = item["probes"][-1]["result"]
    training = probe["training"]
    delta = training["logit_max_abs_delta"]
    if (
        probe["device"] != recipe["device"]
        or not probe.get("name")
        or training["steps"] != 1
        or not math.isfinite(delta)
        or delta <= 0
    ):
        raise ValueError("Trainer failed device or one-step PEFT verification")
    return item


def verify_peft_logits(base, adapter):
    from lorafactory.ml_cli import infer

    plain = infer(str(base), "question : hello", max_new_tokens=1)["logits"]
    adapted = infer(
        str(base), "question : hello", adapter=str(adapter), max_new_tokens=1
    )["logits"]
    if len(plain) != len(adapted) or not plain:
        raise AssertionError("PEFT reload produced an invalid logit vector")
    changes = [abs(a - b) for a, b in zip(plain, adapted)]
    if not all(math.isfinite(value) for value in changes) or max(changes) <= 0:
        raise AssertionError("PEFT reload did not produce finite changed logits")
    return {"logits": len(changes), "max_absolute_difference": max(changes)}


def add_training_data(store, catalog):
    records = [
        {"prompt": f"question : {word}", "completion": f"answer : {answer}"}
        for word, answer in [
            ("hello", "yes"),
            ("world", "no"),
            ("blue", "yes"),
            ("red", "no"),
            ("green", "yes"),
            ("one", "no"),
            ("two", "yes"),
            ("three", "no"),
            ("four", "yes"),
            ("five", "no"),
            ("six", "yes"),
            ("seven", "no"),
        ]
    ]
    path = store.imports / f"synthetic-{uuid.uuid4().hex}.jsonl"
    path.write_text(
        "\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8"
    )
    dataset = catalog.import_local(str(path), "dataset")
    params = {"dataset_id": dataset["id"], "validation_fraction": 0.25, "seed": 42}
    inspection = store.call("data_inspect", params)
    data = store.call(
        "data_prepare", {**params, "expected_digest": inspection["digest"]}
    )["data"]
    if not data["train"] or not data["validation"]:
        raise AssertionError(
            "The fixture requires both training and validation examples"
        )
    mix = store.call("mix_create", {"items": [{"data_id": data["id"]}], "draws": 8})[
        "mix"
    ]
    specialist = store.call(
        "specialist_create", {"name": "Unsloth synthetic smoke", "mix_id": mix["id"]}
    )["specialist"]
    return data, specialist


def training_preset(installation, steps, selection, quantization="none"):
    return dict(
        trainer="unsloth",
        installation_id=installation["id"],
        device=installation["recipe"]["device"],
        dtype="float16",
        quantization=quantization,
        steps=steps,
        save_steps=1,
        rank=4,
        alpha=8,
        max_length=64,
        target_modules=["q_proj", "v_proj"],
        selection=selection,
    )


def launch(store, payload):
    plan = store.call("factory_preview", payload)["plan"]
    if plan.get("rows") and not plan["rows"][0]["eligible"]:
        raise RuntimeError(f"Preview blocked: {plan['rows'][0]['reasons']}")
    runtime = plan["trainer_runtime"]
    expected = payload["preset"]
    if (
        any(plan["preset"][k] != v for k, v in expected.items())
        or runtime["device"] != expected["device"]
        or runtime["id"] != expected["installation_id"]
    ):
        raise ValueError("Training preview changed the requested configuration")
    batch = store.call("factory_launch", {**payload, "expected_digest": plan["digest"]})
    (job,) = batch["jobs"]
    if job["payload"]["plan"]["digest"] != plan["digest"]:
        raise ValueError("Launched a different plan")
    result = run_job(store, job["id"])
    review_store_outputs(store, [job["id"]], "adapter", 1)
    return {"job_id": job["id"], "plan_digest": plan["digest"], **result}


def direct(store, base, specialist, installation, quantization):
    payload = {
        "method": "direct_sft",
        "target_ids": [base["id"]],
        "specialist_id": specialist["id"],
        "preset": training_preset(installation, 3, "best_validation", quantization),
    }
    return launch(store, payload)


def trans(store, data, base, source_adapter, target, installation):
    kit_params = {
        "data_id": data["id"],
        "source_base_id": base["id"],
        "source_adapter_id": source_adapter["id"],
        "authorised_retention": True,
        "settings": {"demonstrations": 3, "synthetic_count": 20, "max_new_tokens": 8},
    }
    plan = store.call("trans_kit_preview", kit_params)["plan"]
    queued = store.call(
        "trans_kit_prepare", {**kit_params, "expected_digest": plan["digest"]}
    )
    kit = run_job(store, queued["job"]["id"])["kit"]
    params = {
        "method": "trans_lora",
        "kit_id": kit["id"],
        "target_ids": [target["id"]],
        "settings": {
            "desired": 2,
            "budget": 24,
            "max_new_tokens": 8,
            "threshold": 0.00001,
            "allow_truncated_teacher": True,
        },
        "preset": training_preset(installation, 2, "final"),
    }
    return launch(store, params)


def check_result(
    store, base_path, result, installation, quantization, steps, validation
):
    """Check measurements and the catalogued build against the actual connector."""
    recipe = installation["recipe"]
    training = result["training"]
    check_training(training, recipe["device"], installation["id"])
    losses = training["losses"]
    if (
        training["steps"] != steps
        or len(losses) != steps
        or not all(map(math.isfinite, losses))
    ):
        raise ValueError("Missing or non-finite training losses")
    checks = store.call("checkpoints", {"id": result["job_id"]})["items"]
    if [c["step"] for c in checks] != list(range(steps, 0, -1)) or any(
        c["modes"] != recipe["recovery_modes"] for c in checks
    ):
        raise ValueError("Missing checkpoints or unexpected recovery modes")
    selected = training["selected_step"]
    if validation:
        history = training["validation"]
        if [v["step"] for v in history] != list(range(1, steps + 1)) or not all(
            math.isfinite(v["validation_loss"]) for v in history
        ):
            raise ValueError("Missing or non-finite validation losses")
        best = min(v["validation_loss"] for v in history)
        if not any(
            v["step"] == selected and v["validation_loss"] == best for v in history
        ):
            raise ValueError("Trainer did not select the lowest validation loss")
    elif selected != steps:
        raise ValueError("Trainer did not select the final checkpoint")
    asset = Catalog(store).verify(result["asset"]["id"])
    metadata = asset["metadata"]
    if (
        asset["kind"] != "adapter"
        or asset["replica"]["status"] != "verified"
        or metadata["training_device"] != recipe["device"]
        or metadata["training_precision"] != "float16"
        or metadata["training_quantization"] != quantization
        or metadata["trainer_installation_id"] != installation["id"]
        or metadata["selected_step"] != selected
    ):
        raise ValueError("Registered adapter differs from the training result")
    return dict(
        checkpoints=checks,
        job_id=result["job_id"],
        plan_digest=result["plan_digest"],
        adapter_id=asset["id"],
        training=training,
        independent_peft_reload=verify_peft_logits(base_path, asset["replica"]["path"]),
    )


def recover(store, original, mode):
    check = original["checkpoints"][-1]
    command = dict(id=original["job_id"], step=check["step"], digest=check["digest"])
    try:
        store.call("recover_training", dict(command, mode="exact"))
    except ValueError as exc:
        if "Unavailable recovery mode" not in str(exc):
            raise
    else:
        raise ValueError("Unsafe exact resume was offered")
    job = store.call("recover_training", dict(command, mode=mode))
    result = run_job(store, job["id"])
    review_store_outputs(store, [job["id"]], "adapter", 1)
    recovery = result["asset"]["metadata"]["recovery"]
    if recovery["digest"] != check["digest"] or recovery["mode"] != mode:
        raise ValueError("Incorrect recovery provenance")
    if (
        mode == "warm_start"
        and result["training"]["losses"][0] == original["training"]["losses"][0]
    ):
        raise ValueError("Warm start did not change the initial training loss")
    return dict(job_id=job["id"], plan_digest=original["plan_digest"], **result)


def write_evidence(root, evidence):
    path = root / "unsloth-evidence.json"
    temporary = path.with_suffix(".json.tmp")
    serialized = json.dumps(evidence, indent=2, allow_nan=False)
    for prefix in {str(root), root.as_posix()}:
        serialized = serialized.replace(json.dumps(prefix)[1:-1], "<scratch>")
    temporary.write_text(serialized + "\n", encoding="utf-8")
    temporary.replace(path)
    return path


def run_checks(root, recipe, args):
    root.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        HF_HOME=str(root / "fixture-hub"),
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
    )
    store = Store(root / "data")
    if any(
        j["status"] in ("queued", "blocked", "running", "paused") for j in store.jobs()
    ):
        raise ValueError(
            "Scratch workspace has unfinished jobs. Use a fresh directory."
        )
    catalog = Catalog(store)
    evidence = dict(
        status="running",
        device=recipe["device"],
        backend=recipe["id"],
        requested_device=args.device,
        platform=recipe["platform"],
        python=recipe["python"].split()[0],
        pins=recipe["packages"],
        fixture="random tiny local Llama, 2 layers, 128 hidden size, float16",
        direct_sft={},
        caveat="Synthetic random model and examples exercise execution, not task quality or performance.",
    )

    def stage(name):
        evidence["stage"] = name
        write_evidence(root, evidence)
        print(f"{recipe['id']} — {name}", file=sys.stderr, flush=True)

    try:
        stage("installation and one-step probe")
        installation = runtime(store, recipe)
        evidence.update(
            runtime_installation=installation["id"],
            probe=installation["probes"][-1]["result"],
        )
        stage("fixture")
        fixture_root = root / "fixtures" / uuid.uuid4().hex
        source_path = fixture_root / "source"
        create_llama_fixture(source_path)
        source = catalog.import_local(str(source_path), "model")
        data, specialist = add_training_data(store, catalog)
        evidence.update(
            training_rows=len(data["train"]), validation_rows=len(data["validation"])
        )
        for quantization in ("none", "4bit"):
            stage(f"direct_sft/{quantization}")
            result = direct(store, source, specialist, installation, quantization)
            evidence["direct_sft"][quantization] = check_result(
                store, source_path, result, installation, quantization, 3, True
            )
        original = evidence["direct_sft"]["none"]
        if args.recovery:
            stage(args.recovery)
            recovered = recover(store, original, args.recovery)
            evidence[args.recovery] = dict(
                parent=original["job_id"],
                step=1,
                exact_rejected=True,
                **check_result(
                    store, source_path, recovered, installation, "none", 3, True
                ),
            )
        if args.trans:
            stage("trans_lora")
            target_path = fixture_root / "target"
            create_llama_fixture(target_path, seed=32)
            target = catalog.import_local(str(target_path), "model")
            adapter = catalog.get_asset(original["adapter_id"])
            transfer = trans(store, data, source, adapter, target, installation)
            evidence["trans_lora"] = dict(
                generated=transfer["generated"],
                accepted=transfer["accepted"],
                labelled=transfer["labelled"],
                caveat="A permissive filter and truncated teacher outputs exercise the random fixture.",
                **check_result(
                    store, target_path, transfer, installation, "none", 2, False
                ),
            )
    except (Exception, KeyboardInterrupt) as exc:
        evidence.update(status="failed", error_type=type(exc).__name__)
        write_evidence(root, evidence)
        raise
    evidence.update(status="succeeded", stage="complete")
    path = write_evidence(root, evidence)
    print(
        json.dumps(
            dict(
                evidence=str(path),
                device=recipe["device"],
                backend=recipe["id"],
                training_modes=list(evidence["direct_sft"]),
                trans=args.trans,
                recovery=args.recovery,
            )
        )
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", help="Disposable, persistent output directory")
    parser.add_argument(
        "--device",
        choices=["auto", *TRAINER_PINS],
        default="auto",
        help="Require this accelerator. Auto selects the only compatible host recipe.",
    )
    parser.add_argument(
        "--trans", action="store_true", help="Also verify Trans-LoRA target training"
    )
    recovery = parser.add_mutually_exclusive_group()
    recovery.add_argument(
        "--warm-start",
        dest="recovery",
        action="store_const",
        const="warm_start",
        help="Require adapter warm start from the first checkpoint",
    )
    recovery.add_argument(
        "--restart",
        dest="recovery",
        action="store_const",
        const="restart",
        help="Restart from the base using the first checkpoint's plan",
    )
    args = parser.parse_args(argv)
    try:
        recipe = select_trainer_recipe(args.device)
    except ValueError as exc:
        parser.error(str(exc))
    if args.recovery and args.recovery not in recipe["recovery_modes"]:
        parser.error(
            f"{recipe['id']} does not support {args.recovery}. Available modes: "
            + ", ".join(recipe["recovery_modes"])
        )
    run_checks(Path(args.scratch).expanduser().resolve(), recipe, args)


if __name__ == "__main__":
    main()
