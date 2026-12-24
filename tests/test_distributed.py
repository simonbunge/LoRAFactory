"""Coordination, consent and failure boundaries with real isolated Stores."""

import json
import time

import pytest
from fastapi.testclient import TestClient

from lorafactory import runner
from lorafactory.catalog import Catalog
from lorafactory.main import create_app, worker_app
from lorafactory.store import Conflict, Store
from lorafactory.workers import _snapshot, poll


@pytest.fixture
def fleet(monkeypatch, tmp_path):
    monkeypatch.setenv(
        "LORAFACTORY_WORKERS", json.dumps({"alpha": "token-a", "beta": "token-b"})
    )
    app = create_app(tmp_path / "centre", schedule=False)
    owner = app.state.store
    worker = Store(tmp_path / "alpha")
    with TestClient(worker_app(owner, 9960)) as client:
        client.headers["authorization"] = "Bearer token-a"
        assert not poll(client, "alpha", worker)
        yield owner, worker, client


def request(operation, params, worker_id="alpha", **kwargs):
    return dict(worker_id=worker_id, operation=operation, params=params, **kwargs)


def submit(owner, details):
    preview = owner.command("remote_preview", details)
    assert preview["eligible"], preview
    return owner.command("remote_execute", dict(details, digest=preview["digest"]))


def test_preparing_a_teacher_does_not_send_benchmark_holdouts(fleet):
    owner, _, _ = fleet
    data = owner.put("prepared_data", {"train": [{"input": "a"}, {"input": "b"}]})
    mix = owner.put("training_mix", {"items": [{"data_id": data["id"]}]})
    cases = owner.put("benchmark_workload", {"cases": [{"input": "holdout"}]})
    training = dict(
        target_ids=[], mix_id=mix["id"], prepare_kit=True, authorised_retention=True
    )
    records = owner.command("remote_preview", request("factory_preview", training))[
        "outbound"
    ]["records"]
    assert {r["id"]: r["rows"] for r in records} == {mix["id"]: 1, data["id"]: 2}
    kit = dict(
        data_id=data["id"],
        source_base_id="",
        source_adapter_id="",
        authorised_retention=True,
    )
    records = owner.command("remote_preview", request("trans_kit_preview", kit))[
        "outbound"
    ]["records"]
    assert [r["id"] for r in records] == [data["id"]]
    transfer = dict(target_ids=[], kit_id="")
    records = owner.command("remote_preview", request("trans_preview", transfer))[
        "outbound"
    ]["records"]
    assert [r["id"] for r in records] == [cases["id"]]


def test_listener_has_no_control_plane_and_worker_receives_no_owner_session(fleet):
    owner, _, worker = fleet
    for path in (
        "/",
        "/api/state",
        "/mcp",
        "/openapi.json",
        "/docs",
        "/static/index.html",
    ):
        assert worker.get(path).status_code == 404
    assert worker.post("/api/user_save", json={"name": "No"}).status_code == 404
    assert worker.post("/worker/beta/claim", json={}).status_code == 403
    assert (
        worker.post(
            "/device/authorize", json={"name": "USB", "identity": "usb"}
        ).json()["verification_uri"]
        == "http://127.0.0.1:9960/#users"
    )
    for op in (
        "runtime_retire_all",
        "control",
        "hub_download",
        "publication_submit",
        "user_save",
        "device_approve",
        "factory_train",
        "engine_shell",
    ):
        with pytest.raises(ValueError, match="Unsupported"):
            owner.command("remote_preview", request(op, {}))
    with pytest.raises(PermissionError):
        owner.command(
            "remote_preview", request("runtime_recipes", {}), scopes=("read",)
        )
    assert not owner.jobs()


def test_auto_resolves_before_consent_and_never_switches(fleet, tmp_path):
    owner, _, client = fleet
    beta = Store(tmp_path / "beta")
    meta = _snapshot(beta, "beta")
    meta.update(name="Secondary", platform="fixture", os={"system": "fixture"})
    client.headers["authorization"] = "Bearer token-b"
    client.post("/worker/beta/heartbeat", json=meta).raise_for_status()
    cmd = request("runtime_recipes", {}, "auto", requirements={"platform": "fixture"})
    preview = owner.command("remote_preview", cmd)
    assert preview["eligible"] and preview["outbound"]["worker_id"] == "beta"
    assert preview["candidates"]["alpha"] and not preview["candidates"]["beta"]
    assert not owner.jobs()
    with pytest.raises(Conflict):
        owner.command(
            "remote_execute", {**cmd, "digest": preview["digest"], "requirements": {}}
        )
    job = owner.command("remote_execute", {**cmd, "digest": preview["digest"]})
    assert job["worker"] == "beta"
    assert not poll(client, "beta", beta)
    assert "snapshot" in owner.job(job["id"])["error"].lower()
    unavailable = request("runtime_recipes", {}, requirements={"ram": 2**62})
    review = owner.command("remote_preview", unavailable)
    assert not review["eligible"]
    with pytest.raises(ValueError, match="ram"):
        owner.command("remote_execute", dict(unavailable, digest=review["digest"]))
    assert len(owner.jobs()) == 1


def test_frozen_record_revision_and_explicit_asset_staging(fleet):
    owner, worker, client = fleet
    path = owner.imports / "dataset.jsonl"
    path.write_text('{"example":"private training string"}', encoding="utf-8")
    item = Catalog(owner).import_local(str(path), "dataset")
    cmd = request("stage_assets", {"asset_ids": [item["id"]]})
    preview = owner.command("remote_preview", cmd)
    assert preview["bytes"] == path.stat().st_size
    assert "private training string" not in json.dumps(preview)
    assert str(owner.root) not in json.dumps(preview)
    assert not Catalog(worker).list_assets()
    job = submit(owner, cmd)
    assert poll(client, "alpha", worker)
    assert owner.job(job["id"])["result"]["response"]["staged"] == [item["id"]]
    assert (
        Catalog(worker).resolve_verified(item["id"], item["manifest_digest"])["path"]
        != item["replica"]["path"]
    )
    prepared = owner.put(
        "prepared_data", {"train": [{"prompt": "do not leak"}], "validation": []}
    )
    altered = submit(
        owner,
        request("data_tokens", {"base_id": item["id"], "data_id": prepared["id"]}),
    )
    assert "do not leak" not in json.dumps(altered)
    owner.put("prepared_data", {"train": [{"prompt": "new"}]}, prepared["id"])
    assert not poll(client, "alpha", worker)
    assert "revision changed" in owner.job(altered["id"])["error"]
    assert not worker.list("prepared_data")


def test_cancellation_leases_progress_and_untrusted_result_fencing(fleet):
    owner, worker, client = fleet
    job = submit(owner, request("runtime_preview", {"id": "scorer-v1"}))
    active = client.post("/worker/alpha/claim", json={}).json()["job"]
    assert active["id"] == job["id"]
    assert not client.post("/worker/alpha/claim", json={}).json()["job"]
    report = dict(
        _snapshot(worker, "alpha"),
        job_id=job["id"],
        attempt=1,
        progress=0.25,
        events=["Worker test"],
    )
    client.post("/worker/alpha/heartbeat", json=report).raise_for_status()
    assert owner.job(job["id"])["progress"] == 0.25
    assert owner.events(job_id=job["id"])[-1]["message"] == "Worker test"
    runner.control(owner, job["id"], "cancel")
    assert client.post("/worker/alpha/heartbeat", json=report).status_code == 409
    runner.control(owner, job["id"], "retry")
    assert client.post("/worker/alpha/claim", json={}).json()["job"]["attempt"] == 2
    final = {"id": job["id"], "attempt": 1, "result": {"response": {}}}
    assert client.post("/worker/alpha/finish", json=final).status_code == 409
    final["attempt"] = 2
    final["result"]["records"] = [dict(kind="user", id="a" * 32, created=time.time())]
    client.post("/worker/alpha/finish", json=final).raise_for_status()
    assert owner.job(job["id"])["status"] == "failed"
    assert not owner.list("user")
    assert client.post("/worker/alpha/finish", json=final).status_code == 409


def test_worker_cannot_finish_expired_lease_or_change_benchmark_target(fleet):
    owner, worker, client = fleet
    exp = owner.put("benchmark_experiment", {"remote_worker": "other", "plan": {}})
    cmd = request("benchmark_launch", {"id": exp["id"]})
    assert not owner.command("remote_preview", cmd)["eligible"]
    with pytest.raises(ValueError, match="worker"):
        from lorafactory.experiments import launch

        launch(owner, exp, 1)
    job = submit(owner, request("runtime_recipes", {}))
    active = client.post("/worker/alpha/claim", json={}).json()["job"]
    with owner.db(True) as db:
        db.execute("UPDATE jobs SET lease=0 WHERE id=?", (active["id"],))
    assert not runner.finish(owner, active, "succeeded")
    runner.reconcile(owner)
    assert owner.job(job["id"])["status"] == "failed"
    assert not poll(client, "alpha", worker)
