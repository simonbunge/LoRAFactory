"""Verify paired trials with real offline CPU model and PEFT adapter inference."""

import argparse
import json
import os
import sys
import tempfile
from contextlib import nullcontext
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

os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    TOKENIZERS_PARALLELISM="false",
)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("base", nargs="?", help="Local base model directory")
parser.add_argument("adapter", nargs="?", help="Local PEFT adapter directory")
parser.add_argument("workspace", nargs="?", help="Optional persistent workspace")
parser.add_argument("--fixture", help="SFT and imported-adapter fixture evidence JSON")
parser.add_argument(
    "--engine",
    default=os.environ.get("LORAFACTORY_SMOKE_ENGINE", "transformers-local"),
    help="Benchmark engine ID",
)
parser.add_argument(
    "--repetitions",
    type=int,
    default=int(os.environ.get("LORAFACTORY_SMOKE_REPETITIONS", "3")),
)
args = parser.parse_args()
if args.fixture:
    if args.base or args.adapter or args.workspace:
        parser.error("--fixture cannot be combined with positional arguments")
    base_path, adapter_path = fixture_paths(args.fixture, include_adapter=True)
else:
    if not args.base or not args.adapter:
        parser.error("supply BASE and ADAPTER, or --fixture")
    base_path, adapter_path = Path(args.base), Path(args.adapter)
if args.repetitions < 1:
    parser.error("--repetitions must be positive")
workspace = (
    nullcontext(args.workspace)
    if args.workspace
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
        "engines": [{"id": args.engine}],
        "workloads": [{"id": workload["id"]}],
        "adapters": [{"id": adapter["id"]}],
        "repetitions": args.repetitions,
    }
    before = store.call("benchmark_preview", spec)
    assert before["counts"]["excluded_cells"] == 1
    probe = store.call(
        "benchmark_probe",
        {
            "base_id": base["id"],
            "adapter_id": adapter["id"],
            "engine_id": args.engine,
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
    review_store_outputs(store, submitted["jobs"], "benchmark", 2 * repetitions)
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
