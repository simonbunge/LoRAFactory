"""Run after check_three_methods.py in the same disposable output directory."""

import json
import os
import sys
from pathlib import Path

os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
)
if __package__:
    from ._fixture_approvals import review_store_outputs
else:
    from _fixture_approvals import review_store_outputs

from lorafactory.catalog import Catalog
from lorafactory.ml_cli import fixture
from lorafactory.runner import control, run_once
from lorafactory.store import Store


def main(root):
    import torch
    from transformers import AutoModelForCausalLM

    root = Path(root).resolve()
    original_run = json.loads((root / "evidence.json").read_text())
    if original_run["data_dir"] != str(root / "data") or not original_run.get(
        "caveat", ""
    ).startswith("Randomly initialised tiny fixtures"):
        raise ValueError(
            "This script only runs on the disposable output from check_three_methods.py"
        )
    store = Store(root / "data")
    kit = store.list("transfer_kit")[0]
    exported = store.call("trans_kit_export", {"kit_id": kit["id"]})
    path = store.imports / "kit-export.json"
    path.write_text(json.dumps(exported))
    kp = {
        "path": str(path),
        "source_base_id": kit["source"]["id"],
        "source_adapter_id": kit["adapter"]["id"],
        "authorised_retention": True,
        "validation_cases": [
            {"text": "question : hello", "expected": 1},
            {"text": "guitar guitar", "expected": 0},
        ],
    }
    imported_preview = store.call("trans_kit_import_preview", kp)["plan"]
    imported = store.call(
        "trans_kit_import", {**kp, "expected_digest": imported_preview["digest"]}
    )["kit"]
    data = store.get(kit["data_id"], "prepared_data")
    Catalog(store).evict(data["dataset_id"])
    store.delete(data["id"])
    (store.imports / "data.jsonl").unlink()
    target_path = root / "target-two"
    fixture(target_path)
    model = AutoModelForCausalLM.from_pretrained(target_path, local_files_only=True)
    with torch.no_grad():
        model.transformer.h[0].attn.c_attn.weight[0, 0] += 0.2
    model.save_pretrained(target_path, safe_serialization=True)
    del model
    target = Catalog(store).import_local(str(target_path), "model")
    common = {
        "kit_id": imported["id"],
        "target_ids": [target["id"]],
        "preset": {"trainer": "cpu_reference", "steps": 2},
    }
    blocked = {**common, "settings": {"desired": 2, "budget": 2, "threshold": 1.0}}
    plan = store.call("trans_preview", blocked)["plan"]
    submitted = store.call(
        "trans_launch", {**blocked, "expected_digest": plan["digest"]}
    )
    job = run_once(store)
    assert (
        job["id"] == submitted["jobs"][0]["id"]
        and job["status"] == "paused"
        and "shortfall" in job["error"]
    ), job
    cache = store.root / "transfers" / job["id"] / "generated.json"
    original = cache.read_bytes()
    stamp = cache.stat().st_mtime_ns
    control(store, job["id"], "resume")
    retry = run_once(store)
    assert retry["status"] == "paused" and retry["attempt"] == 2
    assert cache.read_bytes() == original and cache.stat().st_mtime_ns == stamp
    params = {
        **common,
        "target_ids": [target["id"], original_run["target"]],
        "settings": {
            "desired": 2,
            "budget": 24,
            "max_new_tokens": 8,
            "threshold": 0.00001,
            "allow_truncated_teacher": True,
        },
    }
    plan = store.call("trans_preview", params)["plan"]
    store.call("trans_launch", {**params, "expected_digest": plan["digest"]})
    job = run_once(store)
    assert job["status"] == "succeeded", job
    review_store_outputs(store, [job["id"]], "adapter", 1)
    result = job["result"]
    rerun = run_once(store)
    assert rerun["status"] == "succeeded", rerun
    review_store_outputs(store, [rerun["id"]], "adapter", 1)
    after = [
        x["asset"]["metadata"]["target_base_id"] for x in (result, rerun["result"])
    ]
    assert set(after) == set(params["target_ids"])
    assert len([job for job in store.jobs() if job["action"] == "trans_kit_job"]) == 1
    derived = store.get(result["derived_dataset_id"], "derived_dataset")
    assert len(derived["rows"]) == 2 and len(result["stage_ids"]) == 3
    stages = [store.get(stage_id, "transfer_stage") for stage_id in result["stage_ids"]]
    assert {stage["stage"] for stage in stages} == {
        "generation_and_filtering",
        "teacher_labelling",
        "target_training",
    }
    assert len(plan["benchmark_workloads"]) >= 1
    evidence = {
        "targets_after_removal": after,
        "preparation_jobs": 1,
        "first_target": str(root / "evidence.json"),
        "second_target_asset": target["id"],
        "kit_id": kit["id"],
        "imported_kit_id": imported["id"],
        "import_validation": imported_preview["independent_validation"],
        "dataset_record_deleted": True,
        "dataset_replica_evicted": True,
        "source_data_file_deleted": True,
        "budget_shortfall": retry["error"],
        "resume_attempts": retry["attempt"],
        "resume_reused_identical_cached_stage": True,
        "budget_job_status": retry["status"],
        "benchmark_workloads_checked": len(plan["benchmark_workloads"]),
        "derived_dataset_id": derived["id"],
        "derived_dataset_digest": derived["digest"],
        "stage_ids": result["stage_ids"],
        "second_target": {
            k: result[k]
            for k in ("generated", "accepted", "labelled", "truncated_teacher")
        },
        "filter_threshold": 0.00001,
        "allow_truncated_teacher": True,
        "caveat": "Random tiny fixture with a permissive threshold and explicitly retained truncated teacher outputs. No quality claim.",
    }
    (root / "reuse-evidence.json").write_text(json.dumps(evidence, indent=2))
    print(
        json.dumps(
            {
                "evidence": str(root / "reuse-evidence.json"),
                "second_target": result["asset"]["id"],
            }
        )
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python scripts/check_trans_reuse.py THREE_METHOD_OUTPUT_DIRECTORY"
        )
    main(sys.argv[1])
