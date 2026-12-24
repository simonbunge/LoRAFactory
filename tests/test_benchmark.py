import pytest

from lorafactory.benchmark import (
    paired_comparison,
    pass_at_k,
    preview_experiment,
    score_results,
    validate_workload,
)


def plan():
    return {
        "bases": [{"id": "a"}, {"id": "b"}],
        "engines": [{"id": "x"}, {"id": "y"}],
        "harnesses": [{"id": "direct"}, {"id": "agent"}],
        "generation_presets": [{"id": "p1"}, {"id": "p2"}],
        "workloads": [{"id": "w", "case_count": 50}],
        "repetitions": 3,
        "adapters": [
            {"id": "aa", "target_base": "a", "compatible": True},
            {"id": "bb", "target_base": "b", "compatible": True},
        ],
    }


def test_worked_example_and_exclusion():
    spec = plan()
    counts = preview_experiment(spec)["counts"]
    assert (
        counts["conditions"],
        counts["cells"],
        counts["trials"],
        counts["measured_case_executions"],
        counts["matched_pairs"],
    ) == (16, 32, 96, 4800, 48)
    spec["adapters"][0]["supported_engines"] = ["x"]
    result = preview_experiment(spec)
    assert result["counts"]["excluded_cells"] == 4
    assert result["counts"]["trials"] == 84
    assert result["counts"]["matched_pairs"] == 36
    assert all(c["reason"] for c in result["cells"] if not c["eligible"])


def test_timeout_denominator_warmup_and_missing():
    cases = [{"id": "a", "expected": "yes"}, {"id": "b", "expected": "no"}]
    results = [
        {"case_id": "a", "phase": "warmup", "output": "wrong"},
        {"case_id": "a", "output": "yes"},
        {"case_id": "b", "status": "timeout"},
    ]
    score = score_results(results, cases, {"kind": "exact"})
    assert (
        score["passed"],
        score["expected"],
        score["task_success"],
        score["coverage_complete"],
    ) == (1, 2, 0.5, True)
    assert score_results(results[:-1], cases, {"kind": "exact"})["task_success"] is None


def test_pairing_and_unmatched():
    facts = [
        {
            "condition_id": "x",
            "repetition": 0,
            "seed": 1,
            "adapter": None,
            "value": 0.5,
        },
        {
            "condition_id": "x",
            "repetition": 0,
            "seed": 1,
            "adapter": "a",
            "value": 0.75,
        },
        {
            "condition_id": "x",
            "repetition": 1,
            "seed": 1,
            "adapter": "a",
            "value": 0.25,
        },
    ]
    result = paired_comparison(facts)
    assert (
        result["count"] == 1
        and result["mean_delta"] == 0.25
        and len(result["excluded"]) == 1
    )
    assert pass_at_k(10, 2, 1) == pytest.approx(0.2)


def test_reject_duplicate_case():
    with pytest.raises(ValueError, match="Duplicate"):
        validate_workload(
            {
                "name": "w",
                "cases": [
                    {"id": "a", "prompt": "a", "expected": "x"},
                    {"id": "a", "prompt": "b", "expected": "x"},
                ],
            }
        )


def test_frozen_overlap_and_multidataset_membership(tmp_path):
    from lorafactory.benchmark import handle
    from lorafactory.catalog import Catalog
    from lorafactory.store import Store

    store = Store(tmp_path / "state")
    catalog = Catalog(store)
    base_dir = tmp_path / "base"
    adapter_dir = tmp_path / "adapter"
    base_dir.mkdir()
    adapter_dir.mkdir()
    (base_dir / "weights").write_text("base")
    (adapter_dir / "weights").write_text("adapter")
    base = catalog.import_local(str(base_dir), "model")
    d1 = store.put(
        "prepared_data",
        {"dataset_id": "data1", "digest": "d1", "train": [{"prompt": "overlap"}]},
    )
    d2 = store.put(
        "prepared_data",
        {"dataset_id": "data2", "digest": "d2", "train": [{"prompt": "other"}]},
    )
    mix = store.put(
        "training_mix",
        {
            "digest": "mixdigest",
            "items": [
                {"data_id": d1["id"], "digest": "d1"},
                {"data_id": d2["id"], "digest": "d2"},
            ],
        },
    )
    adapter = catalog.import_local(
        str(adapter_dir),
        "adapter",
        metadata={
            "target_base_id": base["id"],
            "mix_id": mix["id"],
            "mix_digest": "mixdigest",
        },
    )
    store.put(
        "benchmark_probe",
        {
            "adapter_id": adapter["id"],
            "base_id": base["id"],
            "adapter_digest": adapter["manifest_digest"],
            "base_digest": base["manifest_digest"],
            "passed": True,
        },
    )
    workload = handle(
        store,
        "benchmark_workload_create",
        {"name": "eval", "cases": [{"id": "c", "prompt": "overlap", "expected": "x"}]},
    )
    spec = {
        "bases": [base["id"]],
        "engines": ["transformers-local"],
        "workloads": [workload["id"]],
        "adapters": [adapter["id"]],
    }
    plan = handle(store, "benchmark_preview", spec)
    cell = next(c for c in plan["cells"] if c["adapter"])
    assert cell["training_overlap"] == {"status": "contaminated", "case_ids": ["c"]}
    exp = handle(store, "benchmark_freeze", spec)
    for row in exp["plan"]["cells"]:
        trial = store.put(
            "benchmark_result",
            {
                "experiment_id": exp["id"],
                "condition_id": row["condition_id"],
                "adapter": row["adapter"],
                "repetition": 0,
                "seed": 0,
                "training_overlap": row.get("training_overlap", {}),
                "results": [],
            },
        )
        store.put(
            "benchmark_score_pass",
            {
                "trial_id": trial["id"],
                "primary": True,
                "score": {
                    "task_success": 1.0,
                    "coverage_complete": True,
                    "passed": 1,
                    "expected": 1,
                    "cases": [{"status": "succeeded"}],
                },
            },
        )
    report = handle(
        store,
        "benchmark_comparison",
        {"id": exp["id"], "filters": {"training_datasets": ["data1", "data2"]}},
    )
    assert len(report["facts"]) == 1
    assert report["facts"][0]["eligible"] is False
    assert report["comparison"]["count"] == 0


def test_isolation_failure_invalidates_existing_results(tmp_path):
    from lorafactory.benchmark import handle
    from lorafactory.catalog import Catalog
    from lorafactory.store import Store

    store = Store(tmp_path / "state")
    catalog = Catalog(store)
    base_path = tmp_path / "model"
    base_path.mkdir()
    (base_path / "x").write_text("base")
    adapter_path = tmp_path / "adapter"
    adapter_path.mkdir()
    (adapter_path / "x").write_text("adapter")
    base = catalog.import_local(str(base_path), "model")
    adapter = catalog.import_local(
        str(adapter_path), "adapter", metadata={"target_base_id": base["id"]}
    )
    store.put(
        "benchmark_probe",
        {
            "adapter_id": adapter["id"],
            "base_id": base["id"],
            "adapter_digest": adapter["manifest_digest"],
            "base_digest": base["manifest_digest"],
            "passed": True,
        },
    )
    workload = handle(
        store,
        "benchmark_workload_create",
        {"name": "w", "cases": [{"id": "a", "prompt": "q", "expected": "x"}]},
    )
    spec = {
        "bases": [base["id"]],
        "engines": ["transformers-local"],
        "workloads": [workload["id"]],
        "adapters": [adapter["id"]],
    }
    exp = handle(store, "benchmark_freeze", spec)
    for row in exp["plan"]["cells"]:
        trial = store.put(
            "benchmark_result",
            {
                "experiment_id": exp["id"],
                "condition_id": row["condition_id"],
                "adapter": row["adapter"],
                "repetition": 0,
                "seed": 0,
                "training_overlap": {},
                "results": [],
            },
        )
        store.put(
            "benchmark_score_pass",
            {
                "trial_id": trial["id"],
                "primary": True,
                "score": {
                    "task_success": 1.0,
                    "coverage_complete": True,
                    "passed": 1,
                    "expected": 1,
                    "cases": [{"status": "succeeded"}],
                },
            },
        )
    initial = handle(
        store, "benchmark_comparison", {"id": exp["id"], "group_by": ["adapter"]}
    )
    assert initial["comparison"]["count"] == 1
    assert sum(g["trials"] for g in initial["groups"]) == len(initial["facts"]) == 2
    assert all(g["task_success"] == 1 for g in initial["groups"])
    handle(
        store,
        "benchmark_isolation_failure",
        {
            "base_id": base["id"],
            "adapter_id": adapter["id"],
            "evidence": "Repeated prefix returned a different adapter response",
        },
    )
    comparison = handle(store, "benchmark_comparison", {"id": exp["id"]})
    assert comparison["comparison"]["count"] == 0
    assert next(f for f in comparison["facts"] if f["adapter"])["isolation_failure"][
        "evidence"
    ]
    assert handle(store, "benchmark_preview", spec)["counts"]["excluded_cells"] == 1


def test_failed_trial_retry_keeps_one_result(tmp_path, monkeypatch):
    from lorafactory import benchmark
    from lorafactory.catalog import Catalog
    from lorafactory.runner import child, claim, control
    from lorafactory.store import Store

    store = Store(tmp_path / "state")
    source = tmp_path / "base"
    source.mkdir()
    (source / "x").write_text("weights")
    base = Catalog(store).import_local(str(source), "model")
    workload = store.call(
        "benchmark_workload_create",
        {"name": "w", "cases": [{"id": "a", "prompt": "q", "expected": "yes"}]},
    )
    exp = store.call(
        "benchmark_freeze",
        {
            "bases": [base["id"]],
            "engines": ["transformers-local"],
            "workloads": [workload["id"]],
        },
    )
    jobid = store.call("benchmark_launch", {"id": exp["id"]})["jobs"][0]

    def fail(*args):
        raise RuntimeError("temporary engine failure")

    monkeypatch.setattr(benchmark, "_inference", fail)
    job = claim(store)
    child(store, job["id"], job["attempt"])
    assert store.job(jobid)["status"] == "failed"
    store = Store(store.root)  # The owner and subprocess use separate Store instances.
    control(store, jobid, "retry")
    monkeypatch.setattr(
        benchmark, "_inference", lambda *args: {"text": "yes", "active_adapter": None}
    )
    job = claim(store)
    child(store, job["id"], job["attempt"])
    assert store.job(jobid)["status"] == "succeeded"
    with store.db() as db:
        assert (
            db.execute(
                "SELECT count(*) FROM attempts WHERE job_id=?", (jobid,)
            ).fetchone()[0]
            == 2
        )
    from scripts._fixture_approvals import review_store_outputs

    store = Store(store.root)
    assert store.call("benchmark_comparison", {"id": exp["id"]})["facts"] == []
    review_store_outputs(store, [jobid], "benchmark", 1)
    assert len(store.list("benchmark_result")) == 1
    store = Store(store.root)
    assert len(store.call("benchmark_comparison", {"id": exp["id"]})["facts"]) == 1


def test_judge_rescores_retained_output_without_generation(tmp_path, monkeypatch):
    import lorafactory.profiles as profiles
    from lorafactory.benchmark import execute
    from lorafactory.store import Store

    store = Store(tmp_path / "state")
    workload = store.call(
        "benchmark_workload_create",
        {
            "name": "w",
            "cases": [{"id": "a", "prompt": "q", "expected": "private reference"}],
        },
    )
    trial = store.put(
        "benchmark_result",
        {
            "workload_id": workload["id"],
            "experiment_id": "exp",
            "results": [{"case_id": "a", "status": "succeeded", "output": "generated"}],
        },
    )
    seen = []

    def judge(store, profile_id, role, data):
        seen.append(data)
        return {
            "response": {"passed": True, "reason": "ok"},
            "usage": {},
            "model": "mock",
            "profile_id": profile_id,
        }

    monkeypatch.setattr(profiles, "invoke", judge)
    job = store.call(
        "benchmark_score",
        {
            "trial_id": trial["id"],
            "rule": {"kind": "judge", "profile_id": "judge", "rubric": "be accurate"},
        },
    )
    score_pass = execute(store, "benchmark_score_judge", job["payload"], job["id"])
    assert score_pass["score"]["task_success"] == 1
    assert seen[0]["output"] == "generated" and "reference" not in seen[0]
    assert score_pass["primary"] is False


def test_agent_harness_only_exposes_readonly_fixture_and_records_trace(monkeypatch):
    import io
    import json

    from lorafactory.agent_harness import run

    responses = iter(
        [
            {"tool": "list_files"},
            {"tool": "read_file", "path": "note.txt"},
            {"final": "answer"},
        ]
    )
    requests = []

    def local_endpoint(request, timeout):
        assert request.headers["Authorization"] == "Bearer secret"
        requests.append(json.loads(request.data))
        return io.BytesIO(
            json.dumps(
                {"text": json.dumps(next(responses)), "active_adapter": None}
            ).encode()
        )

    monkeypatch.setattr("urllib.request.urlopen", local_endpoint)
    case = {
        "prompt": "Read the file",
        "expected": "private reference",
        "files": {"note.txt": "hello"},
    }
    result = run("http://127.0.0.1:12345", "secret", case)
    assert result["status"] == "succeeded" and result["output"] == "answer"
    assert [entry["tool"] for entry in result["trace"] if entry["event"] == "tool"] == [
        "list_files",
        "read_file",
    ]
    assert all("private reference" not in request["prompt"] for request in requests)


def test_saved_view_restores_metric_definition(tmp_path):
    from lorafactory.store import Store

    store = Store(tmp_path / "state")
    exp = store.put("benchmark_experiment", {"state": "frozen"})
    view = store.call(
        "benchmark_view_save",
        {
            "experiment_id": exp["id"],
            "baseline": "base",
            "filters": {"adapter": ["a"]},
            "grouping": ["adapter"],
            "visualisation": "chart",
        },
    )
    reopened = Store(store.root).get(view["id"], "benchmark_view")
    assert (
        reopened["baseline"] == "base"
        and reopened["filters"] == {"adapter": ["a"]}
        and reopened["grouping"] == ["adapter"]
        and reopened["visualisation"] == "chart"
    )
    assert reopened["metric_definition"] == {
        "id": "task_success",
        "revision": 1,
        "unit": "ratio",
        "direction": "higher",
        "aggregation": "passed/expected",
    }


def test_local_multiple_choice_import(tmp_path):
    from lorafactory.store import Store

    store = Store(tmp_path / "state")
    row = store.call(
        "benchmark_multiple_choice_import",
        {
            "name": "Local quiz",
            "release": "v1",
            "split": "test",
            "cases": [
                {
                    "id": "one",
                    "question": "Pick",
                    "choices": ["red", "blue"],
                    "answer": 1,
                }
            ],
        },
    )
    assert row["cases"][0]["expected"] == "B" and "A. red" in row["cases"][0]["prompt"]
    assert row["source_digest"] and row["release"] == "v1"


def test_performance_warmup_excluded_from_token_throughput(tmp_path, monkeypatch):
    from lorafactory import benchmark
    from lorafactory.catalog import Catalog
    from lorafactory.runner import child, claim
    from lorafactory.store import Store

    store = Store(tmp_path / "state")
    source = tmp_path / "base"
    source.mkdir()
    (source / "x").write_text("weights")
    base = Catalog(store).import_local(str(source), "model")
    workload = store.call(
        "benchmark_workload_create",
        {
            "name": "perf",
            "mode": "performance",
            "cases": [
                {"id": "warm", "phase": "warmup", "prompt": "q"},
                {"id": "measured", "prompt": "q"},
            ],
        },
    )
    spec = {
        "bases": [base["id"]],
        "engines": ["transformers-local"],
        "workloads": [workload["id"]],
    }
    assert (
        store.call("benchmark_preview", spec)["counts"]["measured_case_executions"] == 1
    )
    exp = store.call("benchmark_freeze", spec)
    store.call("benchmark_launch", {"id": exp["id"]})
    monkeypatch.setattr(
        benchmark,
        "_inference",
        lambda *args: {
            "text": "x",
            "input_tokens": 1,
            "output_ids": [1, 2],
            "active_adapter": None,
        },
    )
    # Warm-up takes 5 seconds. Only the following quarter-second counts.
    clock = iter([0.0, 5.0, 10.0, 10.25, 10.25])
    monkeypatch.setattr(benchmark, "perf_counter", lambda: next(clock))
    job = claim(store)
    child(store, job["id"], job["attempt"])
    assert store.job(job["id"])["status"] == "succeeded"
    from scripts._fixture_approvals import review_store_outputs

    store = Store(store.root)
    assert not store.list("benchmark_score_pass")
    review_store_outputs(store, [job["id"]], "benchmark", 1)
    score = store.list("benchmark_score_pass")[0]["score"]
    assert score["expected"] == 1 and score["performance"]["output_tokens"] == 2
    assert score["performance"]["window_seconds"] == 0.25
    assert score["performance"]["aggregate_output_tokens_per_second"] == 8
    assert score["performance"]["first_token_latency"] is None


def test_automatic_isolation_failure_records_both_adapters(tmp_path, monkeypatch):
    import json
    import subprocess
    from types import SimpleNamespace

    from lorafactory.benchmark import execute
    from lorafactory.catalog import Catalog
    from lorafactory.store import Store

    store = Store(tmp_path / "state")
    catalog = Catalog(store)
    paths = []
    for name in ("base", "a", "b"):
        path = tmp_path / name
        path.mkdir()
        (path / "x").write_text(name)
        paths.append(path)
    base = catalog.import_local(str(paths[0]), "model")
    a = catalog.import_local(
        str(paths[1]), "adapter", metadata={"target_base_id": base["id"]}
    )
    b = catalog.import_local(
        str(paths[2]), "adapter", metadata={"target_base_id": base["id"]}
    )
    job = store.call(
        "benchmark_isolation_probe",
        {"base_id": base["id"], "adapter_a": a["id"], "adapter_b": b["id"]},
    )
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(
            returncode=0,
            stdout=json.dumps(
                {"passed": False, "switching": [{"step": 2, "passed": False}]}
            ),
            stderr="",
        ),
    )
    result = execute(store, job["action"], job["payload"], job["id"])
    assert not result["passed"]
    failures = store.list("benchmark_isolation_failure")
    assert {f["adapter_id"] for f in failures} == {a["id"], b["id"]}
    assert all(f["evidence"]["switching"][0]["step"] == 2 for f in failures)
