"""Run a real tiny local model through the loopback read-only agent harness."""

import os
import sys
import tempfile
from pathlib import Path

from lorafactory.catalog import Catalog
from lorafactory.runner import run_once
from lorafactory.store import Store

os.environ.update(
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
)
with tempfile.TemporaryDirectory(prefix="lorafactory-harness-") as tmp:
    store = Store(Path(tmp) / "data")
    base = Catalog(store).import_local(sys.argv[1], "model")
    workload = store.call(
        "benchmark_workload_create",
        {
            "name": "Agent smoke",
            "mode": "custom_agent",
            "cases": [
                {
                    "id": "one",
                    "prompt": "Read note.txt",
                    "expected": "answer",
                    "files": {"note.txt": "answer"},
                    "max_new_tokens": 1,
                    "max_turns": 2,
                }
            ],
        },
    )
    spec = {
        "bases": [base["id"]],
        "engines": ["transformers-local"],
        "harnesses": ["agent-readonly"],
        "workloads": [workload["id"]],
    }
    plan = store.call("benchmark_preview", spec)
    assert plan["counts"]["trials"] == 1
    exp = store.call(
        "benchmark_freeze", {**spec, "expected_manifest_hash": plan["manifest_hash"]}
    )
    store.call("benchmark_launch", {"id": exp["id"]})
    job = run_once(store)
    assert job["status"] == "succeeded", job
    result = store.list("benchmark_result")[0]["results"][0]
    assert result["trace"][0]["event"] == "generation"
    print(
        {
            "job": job["status"],
            "case_status": result["status"],
            "trace_events": len(result["trace"]),
            "score": store.list("benchmark_score_pass")[0]["score"]["task_success"],
        }
    )
