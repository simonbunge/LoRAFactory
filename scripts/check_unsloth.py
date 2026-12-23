"""Run the queued Unsloth Apple Silicon smoke test in disposable storage.

The runtime installation is retained in the specified directory and reused on
later runs. Training uses random tiny local models and synthetic examples.
No pretrained model, dataset, or private model cache is accessed.

Usage: uv run --extra ml python scripts/check_unsloth.py /path/to/scratch
Add --trans to exercise a Trans-LoRA target run after the direct SFT checks.
"""

import argparse
import json
import math
import os
import uuid
from pathlib import Path

os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    TOKENIZERS_PARALLELISM="false",
)

from lorafactory.catalog import Catalog
from lorafactory.ml_cli import infer
from lorafactory.runner import run_once
from lorafactory.store import Store
from lorafactory.unsloth_fixture import create_llama_fixture


def run_job(store, job_id):
    result = run_once(store)
    if not result or result["id"] != job_id or result["status"] != "succeeded":
        raise RuntimeError(
            f"Job {job_id} failed with {result and result.get('message')}"
        )
    return result["result"]


def runtime(store):
    for item in store.list("installation"):
        if (
            item.get("status") == "verified"
            and item.get("recipe", {}).get("id") == "unsloth-mlx"
        ):
            probe = store.call("runtime_probe", {"id": item["id"]})
            try:
                return run_job(store, probe["id"])
            except RuntimeError:
                # The installation may have drifted or its pinned recipe may
                # have changed. Preserve its failed probe and try a fresh one.
                continue
    params = {"id": "unsloth-mlx"}
    preview = store.call("runtime_preview", params)
    submitted = store.call("runtime_install", {**params, "digest": preview["digest"]})
    return run_job(store, submitted["id"])


def verify_peft_logits(base, adapter):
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


def direct(store, base, specialist, installation, quantization):
    payload = {
        "method": "direct_sft",
        "target_ids": [base["id"]],
        "specialist_id": specialist["id"],
        "preset": {
            "trainer": "unsloth",
            "installation_id": installation["id"],
            "device": "mlx",
            "quantization": quantization,
            "rank": 4,
            "alpha": 8,
            "steps": 3,
            "save_steps": 1,
            "max_length": 64,
            "target_modules": ["q_proj", "v_proj"],
            "selection": "best_validation",
        },
    }
    plan = store.call("factory_preview", payload)["plan"]
    if not plan["rows"][0]["eligible"]:
        raise RuntimeError(f"Direct SFT preview blocked: {plan['rows'][0]['reasons']}")
    batch = store.call("factory_launch", {**payload, "expected_digest": plan["digest"]})
    job = batch["jobs"][0]
    result = run_job(store, job["id"])
    return {"job_id": job["id"], "plan_digest": plan["digest"], **result}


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
        "preset": {
            "trainer": "unsloth",
            "installation_id": installation["id"],
            "device": "mlx",
            "quantization": "none",
            "steps": 2,
            "save_steps": 1,
            "rank": 4,
            "alpha": 8,
            "max_length": 64,
            "target_modules": ["q_proj", "v_proj"],
            "selection": "final",
        },
    }
    plan = store.call("factory_preview", params)["plan"]
    queued = store.call("factory_launch", {**params, "expected_digest": plan["digest"]})
    job = queued["jobs"][0]
    return {"job_id": job["id"], **run_job(store, job["id"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", help="Disposable, persistent output directory")
    parser.add_argument(
        "--trans",
        action="store_true",
        help="Also run the synthetic Trans-LoRA workflow",
    )
    parser.add_argument(
        "--warm-start",
        action="store_true",
        help="Start a new job from the first verified MLX checkpoint",
    )
    args = parser.parse_args()
    root = Path(args.scratch).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(root / "fixture-hub")
    store = Store(root / "data")
    catalog = Catalog(store)
    installation = runtime(store)
    fixture_root = root / "fixtures" / uuid.uuid4().hex
    source_path = fixture_root / "source"
    create_llama_fixture(source_path)
    source = catalog.import_local(str(source_path), "model")
    data, specialist = add_training_data(store, catalog)
    summaries = {}
    direct_results = {}
    for quantization in ("none", "4bit"):
        result = direct(store, source, specialist, installation, quantization)
        adapter = result["training"]["output"]
        reload_check = verify_peft_logits(source_path, adapter)
        training = result["training"]
        checks = store.call("checkpoints", {"id": result["job_id"]})["items"]
        assert [c["step"] for c in checks] == [3, 2, 1]
        assert all(c["modes"] == ["warm_start", "restart"] for c in checks)
        assert training["backend"] == "unsloth-mlx" and training["load_check"]["loaded"]
        assert len(training["validation"]) == 3
        assert (
            training["selected_step"]
            == min(training["validation"], key=lambda r: r["validation_loss"])["step"]
        )
        assert result["asset"]["metadata"]["training_quantization"] == quantization
        summaries[quantization] = {
            "checkpoints": checks,
            "job_id": result["job_id"],
            "plan_digest": result["plan_digest"],
            "adapter_id": result["asset"]["id"],
            "training": result["training"],
            "independent_peft_reload": reload_check,
        }
        direct_results[quantization] = result
    evidence = {
        "fixture": "random tiny local Llama, 2 layers, 128 hidden size, float16",
        "runtime_installation": installation["id"],
        "probe": installation["probes"][-1]["result"],
        "pins": installation["recipe"]["packages"],
        "training_rows": len(data["train"]),
        "validation_rows": len(data["validation"]),
        "direct_sft": summaries,
        "caveat": "Synthetic random model and examples exercise execution, not task quality or performance.",
    }
    if args.warm_start:
        original = summaries["none"]
        check = original["checkpoints"][-1]
        command = dict(
            id=original["job_id"], step=check["step"], digest=check["digest"]
        )
        try:
            store.call("recover_training", dict(command, mode="exact"))
        except ValueError as exc:
            assert "Unavailable recovery mode" in str(exc)
        else:
            raise AssertionError("Unsafe exact resume was offered")
        job = store.call("recover_training", dict(command, mode="warm_start"))
        warmed = run_job(store, job["id"])
        assert warmed["training"]["losses"][0] != original["training"]["losses"][0]
        assert warmed["asset"]["metadata"]["recovery"]["digest"] == check["digest"]
        evidence["warm_start"] = dict(
            parent=original["job_id"],
            step=check["step"],
            job_id=job["id"],
            exact_rejected=True,
            training=warmed["training"],
        )
    if args.trans:
        target_path = fixture_root / "target"
        create_llama_fixture(target_path, seed=32)
        target = catalog.import_local(str(target_path), "model")
        transfer = trans(
            store, data, source, direct_results["none"]["asset"], target, installation
        )
        evidence["trans_lora"] = {
            "job_id": transfer["job_id"],
            "adapter_id": transfer["asset"]["id"],
            "training": transfer["training"],
            "independent_peft_reload": verify_peft_logits(
                target_path, transfer["training"]["output"]
            ),
            "generated": transfer["generated"],
            "accepted": transfer["accepted"],
            "labelled": transfer["labelled"],
            "caveat": "A deliberately permissive filter and truncated teacher outputs exercise the random fixture.",
        }
    path = root / "unsloth-evidence.json"
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(evidence, indent=2, allow_nan=False).replace(str(root), "<scratch>")
        + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)
    print(
        json.dumps(
            {
                "evidence": str(path),
                "training_modes": list(summaries),
                "trans": args.trans,
            }
        )
    )


if __name__ == "__main__":
    main()
