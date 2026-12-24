"""Run a real tiny local model through the loopback read-only agent harness."""

import argparse
import os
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _benchmark_fixture import fixture_paths  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("base", nargs="?", help="Local base model directory")
parser.add_argument("--fixture", help="SFT and imported-adapter fixture evidence JSON")
args = parser.parse_args()
if bool(args.base) == bool(args.fixture):
    parser.error("supply BASE or --fixture")
base_path = fixture_paths(args.fixture)[0] if args.fixture else Path(args.base)

os.environ.update(
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
)
with tempfile.TemporaryDirectory(prefix="lorafactory-harness-") as tmp:
    store = Store(Path(tmp) / "data")
    base = Catalog(store).import_local(str(base_path), "model")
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
    review_store_outputs(store, [job["id"]], "benchmark", 1)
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
