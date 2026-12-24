"""Real, offline tiny-model A25 smoke; use a fresh explicit output directory.

Runs on CPU. The transfer threshold is deliberately low because the random
fixture is not a useful language model. Its results do not measure quality.
"""

import json
import os
import sys
from pathlib import Path

os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    TOKENIZERS_PARALLELISM="false",
)
if __package__:
    from ._fixture_approvals import review_store_outputs
else:
    from _fixture_approvals import review_store_outputs

from lorafactory.catalog import Catalog
from lorafactory.ml_cli import fixture
from lorafactory.runner import run_once
from lorafactory.store import Store


def run_job(store):
    job = run_once(store)
    if not job or job["status"] != "succeeded":
        raise RuntimeError(f"Job failed: {job}")
    if job["action"] in ("factory_train", "trans_run"):
        review_store_outputs(store, [job["id"]], "adapter", 1)
    return job["result"]


def main(root):
    import torch
    from transformers import AutoModelForCausalLM

    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    store = Store(root / "data")
    catalog = Catalog(store)
    source_path, target_path = root / "source", root / "target"
    fixture(source_path)
    fixture(target_path)
    model = AutoModelForCausalLM.from_pretrained(target_path, local_files_only=True)
    with torch.no_grad():
        model.transformer.h[0].attn.c_attn.weight[0, 0] += 0.1
    model.save_pretrained(target_path, safe_serialization=True)
    del model
    source = catalog.import_local(str(source_path), "model")
    target = catalog.import_local(str(target_path), "model")
    records = [
        {"prompt": f"question : {x}", "completion": "answer : yes"}
        for x in ["hello", "world", "blue", "red", "yes", "no"]
    ]
    dataset_path = store.imports / "data.jsonl"
    dataset_path.write_text("\n".join(json.dumps(r) for r in records))
    dataset = catalog.import_local(str(dataset_path), "dataset")
    args = {"dataset_id": dataset["id"]}
    inspected = store.call("data_inspect", args)
    data = store.call("data_prepare", {**args, "expected_digest": inspected["digest"]})[
        "data"
    ]
    mix = store.call("mix_create", {"items": [{"data_id": data["id"]}], "draws": 8})[
        "mix"
    ]
    specialist = store.call(
        "specialist_create", {"name": "tiny fixture", "mix_id": mix["id"]}
    )["specialist"]

    # The source teacher is itself produced by the same durable direct SFT service.
    def direct(base):
        p = {
            "method": "direct_sft",
            "target_ids": [base["id"]],
            "specialist_id": specialist["id"],
            "preset": {"trainer": "cpu_reference", "steps": 5},
        }
        plan = store.call("factory_preview", p)["plan"]
        store.call("factory_launch", {**p, "expected_digest": plan["digest"]})
        return run_job(store)["asset"]

    source_adapter = direct(source)
    direct_adapter = direct(target)
    mappings = [
        {
            "source": f"transformer.h.{i}.attn.c_attn",
            "target": f"transformer.h.{i}.attn.c_attn",
        }
        for i in range(2)
    ]
    cp = {
        "method": "cross_lora",
        "source_base_id": source["id"],
        "source_adapter_id": source_adapter["id"],
        "target_ids": [target["id"]],
        "cross_mapping": mappings,
        "preset": {"decomposition_rank": 2, "export_rank": 2},
    }
    cross_plan = store.call("factory_preview", cp)["plan"]
    store.call("factory_launch", {**cp, "expected_digest": cross_plan["digest"]})
    cross_adapter = run_job(store)["asset"]
    kp = {
        "data_id": data["id"],
        "source_base_id": source["id"],
        "source_adapter_id": source_adapter["id"],
        "authorised_retention": True,
        "settings": {"demonstrations": 3, "synthetic_count": 20, "max_new_tokens": 8},
    }
    kit_plan = store.call("trans_kit_preview", kp)["plan"]
    store.call("trans_kit_prepare", {**kp, "expected_digest": kit_plan["digest"]})
    kit = run_job(store)["kit"]
    tp = {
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
        "preset": {"trainer": "cpu_reference", "steps": 2},
    }
    transfer_plan = store.call("factory_preview", tp)["plan"]
    store.call("factory_launch", {**tp, "expected_digest": transfer_plan["digest"]})
    transfer = run_job(store)
    trans_adapter = transfer["asset"]
    for adapter in (direct_adapter, cross_adapter, trans_adapter):
        store.call(
            "benchmark_probe", {"base_id": target["id"], "adapter_id": adapter["id"]}
        )
        run_job(store)
    workload = store.call(
        "benchmark_workload_create",
        {
            "name": "tiny held-out smoke",
            "cases": [
                {
                    "id": "held-out",
                    "prompt": "test",
                    "expected": "yes",
                    "max_new_tokens": 1,
                }
            ],
        },
    )
    spec = {
        "bases": [{"id": target["id"]}],
        "engines": [{"id": "transformers-local"}],
        "workloads": [{"id": workload["id"]}],
        "adapters": [
            {"id": a["id"]} for a in (direct_adapter, cross_adapter, trans_adapter)
        ],
        "repetitions": 3,
    }
    preview = store.call("benchmark_preview", spec)
    assert (
        preview["counts"]["trials"] == 12 and preview["counts"]["matched_pairs"] == 9
    ), preview
    experiment = store.call(
        "benchmark_freeze", {**spec, "expected_manifest_hash": preview["manifest_hash"]}
    )
    submitted = store.call("benchmark_launch", {"id": experiment["id"]})
    for _ in submitted["jobs"]:
        run_job(store)
    review_store_outputs(store, submitted["jobs"], "benchmark", 12)
    report = store.call("benchmark_comparison", {"id": experiment["id"]})
    assert len(report["facts"]) == 12 and report["comparison"]["count"] == 9, report
    pairs = report["comparison"]["pairs"]
    for repetition in range(3):
        match = [row for row in pairs if row["repetition"] == repetition]
        assert (
            len(match) == 3
            and len({(r["condition_id"], r["seed"], r["control"]) for r in match}) == 1
        )
    evidence = {
        "data_dir": str(store.root),
        "source": source["id"],
        "target": target["id"],
        "adapters": {
            "direct_sft": direct_adapter["id"],
            "cross_lora": cross_adapter["id"],
            "trans_lora": trans_adapter["id"],
        },
        "discriminator_validation": kit["validation"],
        "filter_threshold": tp["settings"]["threshold"],
        "synthetic_counts": {
            k: transfer[k]
            for k in ("generated", "accepted", "labelled", "truncated_teacher")
        },
        "transfer_artifacts": {
            "derived_dataset_id": transfer["derived_dataset_id"],
            "stage_ids": transfer["stage_ids"],
        },
        "plan": preview,
        "experiment_id": experiment["id"],
        "comparison": report,
        "caveat": "Randomly initialised tiny fixtures, one held-out case, permissive discriminator threshold and explicitly accepted truncated teacher outputs. No task-quality conclusion.",
    }
    (root / "evidence.json").write_text(json.dumps(evidence, indent=2))
    print(
        json.dumps(
            {"evidence": str(root / "evidence.json"), "trials": 12, "matched_pairs": 9}
        )
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python scripts/check_three_methods.py FRESH_OUTPUT_DIRECTORY"
        )
    main(sys.argv[1])
