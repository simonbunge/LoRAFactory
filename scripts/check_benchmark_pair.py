"""Verify paired trials with real offline CPU model and PEFT adapter inference."""

import json
import os
import sys
import tempfile
from contextlib import nullcontext
from pathlib import Path

from lorafactory.catalog import Catalog
from lorafactory.runner import run_once
from lorafactory.store import Store

os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    TOKENIZERS_PARALLELISM="false",
)
base_path = Path(sys.argv[1])
adapter_path = Path(sys.argv[2])
workspace = (
    nullcontext(sys.argv[3])
    if len(sys.argv) > 3
    else tempfile.TemporaryDirectory(prefix="lorafactory-paired-")
)
with workspace as tmp:
    store = Store(Path(tmp) / "data")
    catalog = Catalog(store)
    base = catalog.import_local(str(base_path), "model")
    adapter = catalog.import_local(
        str(adapter_path), "adapter", metadata={"target_base_id": base["id"]}
    )
    workload = store.call(
        "benchmark_workload_create",
        {
            "name": "held-out CPU smoke",
            "cases": [
                {"id": f"case-{i}", "prompt": p, "expected": "yes", "max_new_tokens": 1}
                for i, p in enumerate(["hello", "world", "question", "test"])
            ],
        },
    )
    spec = {
        "bases": [{"id": base["id"]}],
        "engines": [
            {"id": os.environ.get("LORAFACTORY_SMOKE_ENGINE", "transformers-local")}
        ],
        "workloads": [{"id": workload["id"]}],
        "adapters": [{"id": adapter["id"]}],
        "repetitions": int(os.environ.get("LORAFACTORY_SMOKE_REPETITIONS", "3")),
    }
    before = store.call("benchmark_preview", spec)
    assert before["counts"]["excluded_cells"] == 1
    probe = store.call(
        "benchmark_probe",
        {
            "base_id": base["id"],
            "adapter_id": adapter["id"],
            "engine_id": os.environ.get(
                "LORAFACTORY_SMOKE_ENGINE", "transformers-local"
            ),
        },
    )
    done = run_once(store)
    assert done["status"] == "succeeded", done
    preview = store.call("benchmark_preview", spec)
    repetitions = spec["repetitions"]
    assert (
        preview["counts"]["trials"] == 2 * repetitions
        and preview["counts"]["measured_case_executions"] == 8 * repetitions
    )
    exp = store.call(
        "benchmark_freeze", {**spec, "expected_manifest_hash": preview["manifest_hash"]}
    )
    submitted = store.call("benchmark_launch", {"id": exp["id"]})
    for _ in submitted["jobs"]:
        job = run_once(store)
        assert job["status"] == "succeeded", job
    report = store.call("benchmark_comparison", {"id": exp["id"]})
    assert (
        len(report["facts"]) == 2 * repetitions
        and report["comparison"]["count"] == repetitions
    ), report
    results = [
        x for x in store.list("benchmark_result") if x["experiment_id"] == exp["id"]
    ]
    assert sum(len(x["results"]) for x in results) == 8 * repetitions
    rescore = store.call(
        "benchmark_score",
        {"trial_id": results[0]["id"], "rule": {"kind": "normalized"}},
    )
    assert rescore["primary"] is False
    assert (
        len(
            [
                x
                for x in store.list("benchmark_score_pass")
                if x["trial_id"] == results[0]["id"]
            ]
        )
        == 2
    )
    view = store.call(
        "benchmark_view_save",
        {
            "name": "CPU paired comparison",
            "experiment_id": exp["id"],
            "filters": {},
            "baseline": None,
            "grouping": [],
            "metric": "task_success",
            "visualisation": "datagrid",
        },
    )
    print(
        json.dumps(
            {
                "experiment_id": exp["id"],
                "view_id": view["id"],
                "data_dir": str(store.root),
                "counts": preview["counts"],
                "score_facts": len(report["facts"]),
                "matched_pairs": report["comparison"]["count"],
                "score_passes": 2,
            }
        )
    )
