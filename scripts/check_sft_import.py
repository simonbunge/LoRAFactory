"""Run CPU SFT and benchmark it alongside a separately imported adapter."""

import json
import os
import shutil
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
    if job["action"] == "factory_train":
        review_store_outputs(store, [job["id"]], "adapter", 1)
    return job["result"]


def main(root):
    from safetensors.torch import load_file, save_file

    root = Path(root).resolve()
    if root.exists() and any(root.iterdir()):
        raise ValueError("Choose a fresh output directory")
    root.mkdir(parents=True, exist_ok=True)
    store = Store(root / "data")
    catalog = Catalog(store)
    target_path = root / "target"
    fixture(target_path)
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

    p = {
        "method": "direct_sft",
        "target_ids": [target["id"]],
        "specialist_id": specialist["id"],
        "preset": {"trainer": "cpu_reference", "steps": 5},
    }
    plan = store.call("factory_preview", p)["plan"]
    store.call("factory_launch", {**p, "expected_digest": plan["digest"]})
    direct_adapter = run_job(store)["asset"]

    # Create a distinct compatible PEFT fixture for the import path.
    imported_path = root / "imported-adapter"
    shutil.copytree(direct_adapter["replica"]["path"], imported_path)
    weights_path = imported_path / "adapter_model.safetensors"
    weights = load_file(str(weights_path))
    name = next(iter(weights))
    weights[name] = weights[name].clone()
    weights[name].view(-1)[0] += 0.01
    save_file(weights, str(weights_path))
    imported = catalog.import_local(
        str(imported_path),
        "adapter",
        name="Imported fixture",
        metadata={"target_base_id": target["id"]},
    )
    assert imported["manifest_digest"] != direct_adapter["manifest_digest"]
    for adapter in (direct_adapter, imported):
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
        "adapters": [{"id": a["id"]} for a in (direct_adapter, imported)],
        "repetitions": 3,
    }
    preview = store.call("benchmark_preview", spec)
    assert (
        preview["counts"]["trials"] == 9 and preview["counts"]["matched_pairs"] == 6
    ), preview
    experiment = store.call(
        "benchmark_freeze", {**spec, "expected_manifest_hash": preview["manifest_hash"]}
    )
    submitted = store.call("benchmark_launch", {"id": experiment["id"]})
    for _ in submitted["jobs"]:
        run_job(store)
    review_store_outputs(store, submitted["jobs"], "benchmark", 9)
    report = store.call("benchmark_comparison", {"id": experiment["id"]})
    assert len(report["facts"]) == 9 and report["comparison"]["count"] == 6, report
    pairs = report["comparison"]["pairs"]
    for repetition in range(3):
        match = [row for row in pairs if row["repetition"] == repetition]
        assert (
            len(match) == 2
            and len({(r["condition_id"], r["seed"], r["control"]) for r in match}) == 1
        )
    evidence = {
        "data_dir": str(store.root),
        "target": target["id"],
        "adapters": {"direct_sft": direct_adapter["id"], "imported": imported["id"]},
        "plan": preview,
        "experiment_id": experiment["id"],
        "comparison": report,
        "caveat": "Randomly initialised tiny fixture and one held-out case. No task-quality conclusion.",
    }
    (root / "evidence.json").write_text(json.dumps(evidence, indent=2))
    print(
        json.dumps(
            {"evidence": str(root / "evidence.json"), "trials": 9, "matched_pairs": 6}
        )
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(
            "Usage: python scripts/check_sft_import.py FRESH_OUTPUT_DIRECTORY"
        )
    main(sys.argv[1])
