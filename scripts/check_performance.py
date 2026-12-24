"""Offline performance measurement smoke test using a local model."""

import argparse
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

with tempfile.TemporaryDirectory(prefix="lorafactory-performance-") as tmp:
    store = Store(Path(tmp) / "data")
    base = Catalog(store).import_local(str(base_path), "model")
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
    review_store_outputs(store, [job["id"]], "benchmark", 1)
    score = store.list("benchmark_score_pass")[0]["score"]
    assert (
        score["performance"]["output_tokens"] > 0
        and score["performance"]["window_seconds"] > 0
    )
    print(score["performance"])
