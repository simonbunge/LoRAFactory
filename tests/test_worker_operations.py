"""Remote operations stay within the assigned inputs and child attempts."""

import threading
from pathlib import Path

import pytest

from lorafactory import runner, worker_files, worker_operations
from lorafactory.catalog import Catalog, manifest
from lorafactory.store import Store


def remote(operation, params=None, inputs=None):
    return {
        "id": "a" * 32,
        "attempt": 1,
        "payload": {
            "operation": operation,
            "params": params or {},
            "inputs": inputs or [],
            "assets": [],
        },
    }


@pytest.fixture
def context(tmp_path, monkeypatch):
    store = Store(tmp_path / "worker")
    seen = []

    def download(client, identity, job, local):
        assert local is store and identity == "node"
        seen.append("download")
        return {}

    def upload(client, identity, job, path):
        path = str(path)
        seen.append(("upload", path))
        return {
            "upload_id": "b" * 32,
            "manifest": manifest(path),
            "is_file": Path(path).is_file(),
        }

    monkeypatch.setattr(worker_files, "download_assets", download)
    monkeypatch.setattr(worker_files, "upload_tree", upload)
    return store, seen


def test_rejects_unreviewed_operation_and_cancelled_attempt(context):
    store, seen = context
    cancel = threading.Event()
    with pytest.raises(ValueError, match="Unsupported"):
        worker_operations.execute(
            None, "node", remote("publication_submit"), store, cancel
        )
    cancel.set()
    with pytest.raises(ValueError, match="cancelled"):
        worker_operations.execute(None, "node", remote("stage_assets"), store, cancel)
    assert not seen


def test_stage_assets_preserves_inputs_and_rejects_changed_ids(context):
    store, seen = context
    record = {
        "id": "c" * 32,
        "kind": "benchmark_workload",
        "name": "Frozen",
        "cases": [],
        "created": 42.0,
    }
    job = remote("stage_assets", inputs=[record])
    result = worker_operations.execute(None, "node", job, store, threading.Event())
    assert store.get(record["id"]) == record
    assert result == {
        "response": {"staged": []},
        "children": [],
        "assets": [],
        "records": [],
        "checkpoints": [],
        "artifacts": [],
        "events": [],
        "events_truncated": False,
    }
    worker_operations.execute(None, "node", job, store, threading.Event())
    changed = {**record, "name": "Different"}
    with pytest.raises(ValueError, match="different record"):
        worker_operations.execute(
            None,
            "node",
            remote("stage_assets", inputs=[changed]),
            store,
            threading.Event(),
        )
    with pytest.raises(ValueError, match="invalid identity or kind"):
        worker_operations.execute(
            None,
            "node",
            remote("stage_assets", inputs=[{**record, "kind": "profile"}]),
            store,
            threading.Event(),
        )
    assert seen == ["download"] * 4


def test_child_tree_uploads_outputs_and_never_runs_unrelated_jobs(
    context, tmp_path, monkeypatch
):
    store, seen = context
    unrelated = store.enqueue("worker_probe", {"worker_id": "local"})
    parent = store.enqueue("factory_train", {"plan": {"method": "direct_sft"}})
    source = tmp_path / "output"
    source.mkdir()
    (source / "adapter.safetensors").write_bytes(b"trained")
    calls = []

    def command(action, params, actor=None, key=None):
        assert action == "factory_launch" and params["target_ids"] == ["base"]
        assert actor == "remote:node" and key == f"remote:{'a' * 32}:1"
        return {"jobs": [parent]}

    monkeypatch.setattr(store, "command", command)
    original_call = store.call

    def call(action, params):
        if action == "checkpoints":
            return {"items": []}
        return original_call(action, params)

    monkeypatch.setattr(store, "call", call)

    def run(local, shutdown=None, only_id=None):
        assert shutdown is cancel
        calls.append(only_id)
        if only_id == parent["id"]:
            Catalog(store).import_local(
                str(source), "adapter", metadata={"target_base_id": "base"}
            )
            store.put("benchmark_result", {"job_id": only_id, "result": "ok"})
            followup = store.enqueue("trans_kit_job", {})
            with store.db(True) as db:
                db.execute(
                    "UPDATE jobs SET parent=? WHERE id=?", (only_id, followup["id"])
                )
        with store.db(True) as db:
            db.execute(
                "UPDATE jobs SET status='succeeded',result='{}' WHERE id=?", (only_id,)
            )
        return store.job(only_id)

    monkeypatch.setattr(runner, "run_once", run)
    cancel = threading.Event()
    result = worker_operations.execute(
        None,
        "node",
        remote("factory_launch", {"target_ids": ["base"], "method": "direct_sft"}),
        store,
        cancel,
    )
    assert len(calls) == 2 and unrelated["id"] not in calls
    assert all(item["status"] == "succeeded" for item in result["children"])
    assert store.job(unrelated["id"])["status"] == "queued"
    assert result["records"][0]["kind"] == "benchmark_result"
    assert len(result["assets"]) == 1
    asset = result["assets"][0]
    assert asset["descriptor"]["kind"] == "adapter"
    assert "replicas" not in asset["descriptor"] and "source" not in asset["descriptor"]
    assert asset["pointer"]["manifest"] == asset["descriptor"]["manifest"]
    assert seen[0] == "download" and seen[1][0] == "upload"


def test_failed_child_reports_failure_and_retains_produced_asset(
    context, tmp_path, monkeypatch
):
    store, _ = context
    job = store.enqueue("conversion_job", {})
    monkeypatch.setattr(store, "command", lambda *a, **k: {"job": job})
    source = tmp_path / "adapter"
    source.mkdir()
    (source / "data").write_bytes(b"valid")

    def run(local, shutdown=None, only_id=None):
        Catalog(store).import_local(str(source), "adapter")
        with store.db(True) as db:
            db.execute(
                "UPDATE jobs SET status='failed',error=? WHERE id=?",
                ("bad credentials secret-value", only_id),
            )
        return store.job(only_id)

    monkeypatch.setattr(runner, "run_once", run)
    monkeypatch.setenv("LORAFACTORY_WORKER_TOKEN", "secret-value")
    result = worker_operations.execute(
        None,
        "node",
        remote(
            "conversion_launch",
            {"base_id": "base", "adapter_id": "adapter", "method": "merge"},
        ),
        store,
        threading.Event(),
    )
    assert result["children"][0]["status"] == "failed"
    assert "secret-value" not in str(result)
    assert len(result["assets"]) == 1 and "failed" in result["error"]


def test_checkpoints_upload_and_cross_lora_does_not_invent_checkpoints(
    context, monkeypatch
):
    store, seen = context
    parent = store.enqueue("factory_train", {"plan": {"method": "direct_sft"}})
    monkeypatch.setattr(store, "command", lambda *a, **k: {"jobs": [parent]})
    root = store.root / "training" / parent["id"] / "attempt-1" / "checkpoints"
    stage = root / "temp"
    stage.mkdir(parents=True)
    (stage / "resume.json").write_text("{}")
    digest = manifest(stage)["digest"]
    stage.rename(root / ("2-" + digest))
    original_call = store.call

    def call(action, params):
        if action == "checkpoints":
            return {"items": [{"step": 2, "digest": digest, "modes": ["warm_start"]}]}
        return original_call(action, params)

    monkeypatch.setattr(store, "call", call)

    def run(local, shutdown=None, only_id=None):
        with store.db(True) as db:
            db.execute("UPDATE jobs SET status='succeeded' WHERE id=?", (only_id,))
        return store.job(only_id)

    monkeypatch.setattr(runner, "run_once", run)
    result = worker_operations.execute(
        None,
        "node",
        remote("factory_launch", {"target_ids": ["base"]}),
        store,
        threading.Event(),
    )
    assert result["checkpoints"][0]["digest"] == digest
    assert result["checkpoints"][0]["child_id"] == parent["id"]
    assert len([row for row in seen if isinstance(row, tuple)]) == 1
    assert (
        worker_operations._checkpoints(
            store,
            [{"action": "factory_train", "method": "cross_lora"}],
            None,
            "node",
            remote("stage_assets"),
            threading.Event(),
        )
        == []
    )


def test_historical_workload_ids_and_hf_metadata_are_preserved(context, monkeypatch):
    store, _ = context
    record = {
        "id": "old-series:org/benchmark-v1",
        "kind": "benchmark_workload",
        "name": "hf_model",
        "cases": [],
        "created": 42.0,
    }
    monkeypatch.setenv("LORAFACTORY_WORKER_TOKEN", "actual-private-secret")
    worker_operations.execute(
        None, "node", remote("stage_assets", inputs=[record]), store, threading.Event()
    )
    assert store.get(record["id"]) == record
    assert worker_operations._clean(
        {
            "file": "hf_model.safetensors",
            "token": "actual-private-secret",
            "log": "actual-private-secret",
        }
    ) == {"file": "hf_model.safetensors", "token": "[redacted]", "log": "[redacted]"}


def test_retransmitted_completed_trial_resends_results_and_fails_if_missing(
    context, monkeypatch
):
    store, _ = context
    trial = "b" * 64
    queued = store.enqueue(
        "benchmark_trial", {"experiment_id": "experiment", "trial_id": trial}
    )
    store.put("benchmark_result", {"job_id": queued["id"]}, id=trial)
    score = store.put("benchmark_score_pass", {"trial_id": trial})
    with store.db(True) as db:
        db.execute("UPDATE jobs SET status='succeeded' WHERE id=?", (queued["id"],))
    monkeypatch.setattr(store, "command", lambda *a, **k: {"jobs": [queued["id"]]})
    monkeypatch.setattr(
        runner,
        "run_once",
        lambda *_a, **_k: pytest.fail("A completed trial must not run again"),
    )
    result = worker_operations.execute(
        None,
        "node",
        remote("benchmark_launch", {"id": "experiment"}),
        store,
        threading.Event(),
    )
    assert {record["id"] for record in result["records"]} == {trial, score["id"]}
    store.delete(score["id"])
    with pytest.raises(ValueError, match="score output is missing"):
        worker_operations.execute(
            None,
            "node",
            remote("benchmark_launch", {"id": "experiment"}),
            store,
            threading.Event(),
        )


def test_fresh_benchmark_launch_retries_only_failed_trials(context, monkeypatch):
    store, _ = context
    store.put("benchmark_experiment", {"state": "complete"}, id="experiment")
    trial = "d" * 64
    failed = store.enqueue(
        "benchmark_trial", {"experiment_id": "experiment", "trial_id": trial}
    )
    with store.db(True) as db:
        db.execute("UPDATE jobs SET status='failed' WHERE id=?", (failed["id"],))
    monkeypatch.setattr(store, "command", lambda *a, **k: {"jobs": [failed["id"]]})

    def run(local, shutdown=None, only_id=None):
        assert store.job(only_id)["status"] == "queued"
        store.put("benchmark_result", {"job_id": only_id}, id=trial)
        store.put("benchmark_score_pass", {"trial_id": trial})
        with store.db(True) as db:
            db.execute("UPDATE jobs SET status='succeeded' WHERE id=?", (only_id,))
        return store.job(only_id)

    monkeypatch.setattr(runner, "run_once", run)
    result = worker_operations.execute(
        None,
        "node",
        remote("benchmark_launch", {"id": "experiment"}),
        store,
        threading.Event(),
    )
    assert result["children"][0]["status"] == "succeeded"
    assert store.get("experiment")["state"] == "running"


def test_retransmitted_successful_child_reuploads_existing_asset(
    context, tmp_path, monkeypatch
):
    store, seen = context
    source = tmp_path / "asset"
    source.mkdir()
    (source / "hf_model.safetensors").write_bytes(b"bytes")
    asset = Catalog(store).import_local(str(source), "adapter")
    from lorafactory.store import encode

    child = store.enqueue("conversion_job", {})
    with store.db(True) as db:
        db.execute(
            "UPDATE jobs SET status='succeeded',result=? WHERE id=?",
            (encode({"asset": asset}), child["id"]),
        )
    monkeypatch.setattr(store, "command", lambda *a, **k: {"job": child})
    result = worker_operations.execute(
        None,
        "node",
        remote(
            "conversion_launch",
            {"base_id": "base", "adapter_id": "adapter", "method": "merge"},
        ),
        store,
        threading.Event(),
    )
    assert (
        result["assets"][0]["descriptor"]["manifest"]["files"][0]["path"]
        == "hf_model.safetensors"
    )
    assert len([row for row in seen if isinstance(row, tuple)]) == 1


def test_stage_files_are_checked_and_uploaded_with_semantic_digest(
    context, monkeypatch
):
    import hashlib

    from lorafactory.store import encode

    store, seen = context
    stage = store.root / "transfers" / "generated.json"
    stage.parent.mkdir(parents=True)
    data = {"records": [{"candidate": "hello"}], "accepted": []}
    digest = hashlib.sha256(encode(data).encode()).hexdigest()
    stage.write_text(
        encode({"result": data, "result_digest": digest, "inputs_digest": "original"})
    )
    record = store.put(
        "transfer_stage", {"artifact_path": str(stage), "artifact_digest": digest}
    )
    items = worker_operations._stage_artifacts(
        store, [record], None, "node", remote("stage_assets"), threading.Event()
    )
    assert items[0]["record_id"] == record["id"]
    assert items[0]["field"] == "artifact_path"
    assert items[0]["artifact_digest"] == digest
    assert items[0]["pointer"]["is_file"]
    assert items[0]["pointer"]["manifest"] == manifest(stage)
    assert len(seen) == 1
    stage.write_text(encode({"result": {"tampered": True}, "result_digest": digest}))
    with pytest.raises(ValueError, match="digest changed"):
        worker_operations._stage_artifacts(
            store, [record], None, "node", remote("stage_assets"), threading.Event()
        )


def test_child_events_are_returned_and_credential_values_redacted(context, monkeypatch):
    store, _ = context
    child = store.enqueue("conversion_job", {})
    monkeypatch.setattr(store, "command", lambda *a, **k: {"job": child})
    monkeypatch.setenv("LORAFACTORY_WORKER_TOKEN", "private-value")

    def run(local, shutdown=None, only_id=None):
        with store.db(True) as db:
            db.execute(
                "INSERT INTO events(job_id,message,created) VALUES(?,?,?)",
                (only_id, "loading hf_model private-value", 1.0),
            )
            db.execute("UPDATE jobs SET status='succeeded' WHERE id=?", (only_id,))
        return store.job(only_id)

    monkeypatch.setattr(runner, "run_once", run)
    result = worker_operations.execute(
        None,
        "node",
        remote(
            "conversion_launch",
            {"base_id": "base", "adapter_id": "adapter", "method": "merge"},
        ),
        store,
        threading.Event(),
    )
    assert any("hf_model [redacted]" in event["message"] for event in result["events"])
    assert not result["events_truncated"]
