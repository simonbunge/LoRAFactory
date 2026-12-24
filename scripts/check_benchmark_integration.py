"""Real offline CPU benchmark smoke check using a locally generated model."""

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

if __package__:
    from ._fixture_approvals import review_store_outputs
else:
    from _fixture_approvals import review_store_outputs

from lorafactory.catalog import Catalog
from lorafactory.runner import run_once
from lorafactory.store import Store

os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    OMP_NUM_THREADS="1",
    TOKENIZERS_PARALLELISM="false",
)
with tempfile.TemporaryDirectory(prefix="lorafactory-benchmark-") as tmp:
    root = Path(tmp)
    model = root / "model"
    subprocess.run(
        [sys.executable, "-m", "lorafactory.ml_cli", "fixture", "--output", str(model)],
        check=True,
        capture_output=True,
        text=True,
    )
    store = Store(root / "data")
    asset = Catalog(store).import_local(str(model), "model")
    workload = store.call(
        "benchmark_workload_create",
        {
            "name": "CPU smoke",
            "cases": [{"id": "case-1", "prompt": "hello", "expected": "yes"}],
        },
    )
    selection = {
        "bases": [{"id": asset["id"]}],
        "engines": [{"id": "transformers-local"}],
        "workloads": [{"id": workload["id"]}],
        "repetitions": 1,
    }
    preview = store.call("benchmark_preview", selection)
    exp = store.call(
        "benchmark_freeze",
        {**selection, "expected_manifest_hash": preview["manifest_hash"]},
    )
    jobs = store.call("benchmark_launch", {"id": exp["id"]})
    assert jobs["count"] == 1
    result = run_once(store)
    assert result["status"] == "succeeded", result
    review_store_outputs(store, jobs["jobs"], "benchmark", 1)
    report = store.call("benchmark_comparison", {"id": exp["id"]})
    assert len(report["facts"]) == 1
    print(
        json.dumps(
            {
                "preview": preview["counts"],
                "job": result["status"],
                "facts": len(report["facts"]),
                "score": report["facts"][0]["value"],
            }
        )
    )
