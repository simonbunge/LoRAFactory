"""Offline performance measurement smoke test using a local model."""

import sys
import tempfile
from pathlib import Path

from lorafactory.catalog import Catalog
from lorafactory.runner import run_once
from lorafactory.store import Store

with tempfile.TemporaryDirectory(prefix="lorafactory-performance-") as tmp:
    store = Store(Path(tmp) / "data")
    base = Catalog(store).import_local(sys.argv[1], "model")
    workload = store.call(
        "benchmark_workload_create",
        {
            "name": "Timing smoke",
            "mode": "performance",
            "cases": [
                {
                    "id": "warm",
                    "phase": "warmup",
                    "prompt": "hello",
                    "max_new_tokens": 1,
                },
                {"id": "measured", "prompt": "world", "max_new_tokens": 2},
            ],
        },
    )
    spec = {
        "bases": [base["id"]],
        "engines": ["transformers-local"],
        "workloads": [workload["id"]],
    }
    preview = store.call("benchmark_preview", spec)
    assert preview["counts"]["measured_case_executions"] == 1
    exp = store.call(
        "benchmark_freeze", {**spec, "expected_manifest_hash": preview["manifest_hash"]}
    )
    store.call("benchmark_launch", {"id": exp["id"]})
    job = run_once(store)
    assert job["status"] == "succeeded", job
    score = store.list("benchmark_score_pass")[0]["score"]
    assert (
        score["performance"]["output_tokens"] > 0
        and score["performance"]["window_seconds"] > 0
    )
    print(score["performance"])
