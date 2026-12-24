"""Upgrade boundaries for jobs and historical records from LoRAFactory 0.5.0."""

import json
import time

import pytest
from fastapi.testclient import TestClient

from lorafactory import device_auth, maintenance, retirement, runner, users
from lorafactory.catalog import Catalog
from lorafactory.main import create_app
from lorafactory.store import Store, encode


def legacy(store, uid, action, payload, status="queued", worker="local", result=None):
    """Insert an old queue row without going through the new submission guard."""
    with store.db(True) as db:
        db.execute(
            """INSERT INTO jobs(id,action,payload,status,worker,actor,created,updated,dependencies,result)
               VALUES(?,?,?,?,?,'owner',1,1,'[]',?)""",
            (uid, action, encode(payload), status, worker, encode(result)),
        )


def test_upgrade_twice_and_restore_preserve_legacy_history(tmp_path):
    root, backup = tmp_path / "centre", tmp_path / "backup"
    store = Store(root)
    owner = store.command("user_save", {"name": "Contributor"})
    with store.db(True) as db:
        device_auth.ensure(db)
        db.execute(
            "INSERT INTO worker_credentials VALUES(?,?,?,?,NULL)",
            ("offline", "fixture", owner["id"], time.time()),
        )
        db.execute(
            "INSERT INTO workers VALUES(?,?,?)",
            (
                "offline",
                encode({"capabilities": ["trans_launch", "factory_launch"]}),
                1,
            ),
        )
    layout = store.put(
        "benchmark_view", {"name": "Old view", "layout": {"columns": ["task_success"]}}
    )
    trial = store.put(
        "benchmark_result",
        {"production_method": "cross_lora", "results": [{"task_success": 1}]},
    )
    kit = store.put(
        "transfer_kit",
        {"authorised_retention": True, "demonstrations": [{"text": "private"}]},
    )
    path = store.imports / "original.gguf"
    path.write_bytes(b"retained fixture")
    adapter = Catalog(store).import_local(
        str(path),
        "adapter",
        metadata={"production_method": "trans_lora", "kit_id": kit["id"]},
    )
    legacy(store, "projection", "factory_train", {"plan": {"method": "cross_lora"}})
    legacy(store, "kit", "trans_kit_job", {}, "blocked")
    legacy(store, "transfer", "trans_run", {}, "paused")
    legacy(
        store,
        "mixed",
        "factory_train",
        {
            "plan": {
                "method": "direct_sft",
                "kit_preparation": {"authorised_retention": True},
            }
        },
    )
    legacy(
        store,
        "worker",
        "remote_execute",
        {"operation": "trans_launch", "params": {}},
        "queued",
        "offline",
    )
    legacy(
        store,
        "historic",
        "remote_execute",
        {"operation": "trans_launch"},
        "succeeded",
        "offline",
        {"checkpoints": [{"child_id": "child"}]},
    )
    legacy(
        store,
        "recovery",
        "remote_execute",
        {"operation": "recover_training", "params": {"id": "child"}},
        "queued",
        "offline",
    )
    legacy(store, "failed", "trans_run", {}, "failed")
    legacy(
        store,
        "ordinary",
        "factory_train",
        {"plan": {"method": "direct_sft", "kit_id": None}},
    )
    legacy(
        store,
        "evaluation",
        "benchmark_trial",
        {"production_method": "trans_lora", "adapter": adapter["id"]},
    )

    def check():
        current = Store(root)
        runner.reconcile(current, True)
        for uid in ("projection", "transfer", "kit", "worker", "mixed", "recovery"):
            job = current.job(uid)
            assert job["status"] == "cancelled" and job["attempt"] == 0
            assert "retired" in job["message"]
            assert len(current.events(job_id=uid)) == 1
            with pytest.raises(ValueError, match="retired"):
                current.command("control", {"id": uid, "action": "retry"})
        assert current.job("historic")["status"] == "succeeded"
        assert current.job("failed")["status"] == "failed"
        assert current.job("failed")["retired_reason"]
        assert (
            current.job("ordinary")["status"]
            == current.job("evaluation")["status"]
            == "queued"
        )
        assert users.owner_id(current, "offline") == owner["id"]
        assert current.command("workers", {})["workers"][-1]["capabilities"] == [
            "factory_launch"
        ]
        assert current.get(layout["id"]) == layout and current.get(trial["id"]) == trial
        assert (
            current.command("trans_kit_export", {"kit_id": kit["id"]})["kit"][
                "demonstrations"
            ]
            == kit["demonstrations"]
        )
        with pytest.raises(PermissionError):
            current.command(
                "trans_kit_export", {"kit_id": kit["id"]}, actor="user:" + owner["id"]
            )
        restored = Catalog(current).get_asset(adapter["id"])
        assert (
            restored["metadata"] == adapter["metadata"]
            and restored["manifest_digest"] == adapter["manifest_digest"]
        )

    check()
    check()
    maintenance.backup(root, backup)
    root.rename(tmp_path / "preserved")
    maintenance.restore(root, backup)
    check()


def test_claim_and_replay_guards_before_startup(tmp_path):
    store = Store(tmp_path)
    legacy(store, "old", "factory_train", {"plan": {"method": "cross_lora"}})
    legacy(store, "paused", "trans_run", {}, "paused")
    legacy(
        store,
        "remote",
        "remote_execute",
        {"operation": "factory_launch", "params": {"prepare_kit": True}},
        worker="worker",
    )
    with pytest.raises(ValueError, match="retired"):
        runner.control(store, "paused", "resume")
    with pytest.raises(ValueError, match="retired"):
        store.enqueue("trans_kit_job", {})
    with pytest.raises(ValueError, match="retired"):
        store.command("recover_training", {"id": "old"})
    assert runner.claim(store, "worker") is None
    assert store.job("remote")["status"] == "cancelled"
    ordinary = store.enqueue("worker_probe", {})
    assert runner.claim(store)["id"] == ordinary["id"]
    assert store.job("old")["status"] == "cancelled"
    with store.db() as db:
        assert not db.execute(
            "SELECT * FROM attempts WHERE job_id IN ('old','remote')"
        ).fetchall()


def test_retired_http_and_mcp_and_old_request_keys(tmp_path):
    app = create_app(tmp_path, False, "test-token", ["*"])
    store = app.state.store
    with TestClient(app, base_url="http://localhost:8790") as client:
        client.get("/").raise_for_status()
        for op in retirement.RETIRED_ACTIONS:
            response = client.post("/api/" + op, json={})
            assert response.status_code == 410 and "retired" in response.text
        for action, p in (
            ("factory_launch", {"method": "cross_lora", "target_ids": []}),
            ("factory_preview", {"method": "trans_lora", "target_ids": []}),
            ("factory_launch", {"prepare_kit": True, "target_ids": []}),
            (
                "campaign_preview",
                {"name": "old", "job_budget": 1, "entries": [{"method": "trans_lora"}]},
            ),
        ):
            response = client.post("/api/" + action, json=p)
            assert response.status_code == 400 and "retired" in response.text

        def rpc(method, params):
            return client.post(
                "/mcp",
                headers={
                    "Authorization": "Bearer test-token",
                    "Accept": "application/json, text/event-stream",
                },
                json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
            ).json()["result"]

        tools = {t["name"]: t for t in rpc("tools/list", {})["tools"]}
        assert not set(tools).intersection(retirement.RETIRED_ACTIONS)
        assert "prepare_kit" not in json.dumps(tools["factory_launch"])
        p = {"method": "cross_lora", "target_ids": []}
        result = rpc(
            "tools/call", {"name": "factory_launch", "arguments": {"params": p}}
        )
        assert result["isError"] and "retired" in str(result)
        with store.db(True) as db:
            db.execute(
                "INSERT INTO requests VALUES('owner','factory_launch','old','previous','{}')"
            )
        with pytest.raises(ValueError, match="retired"):
            store.command("factory_launch", p, key="old")
        assert not store.jobs()
