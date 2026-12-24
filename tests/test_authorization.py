"""End-to-end server authority checks across the account and worker interfaces."""

from contextlib import ExitStack

import pytest
from fastapi.testclient import TestClient

from lorafactory import approvals, runner
from lorafactory.catalog import Catalog
from lorafactory.main import create_app, worker_app
from lorafactory.store import Store
from lorafactory.workers import poll


@pytest.fixture
def users(tmp_path, monkeypatch):
    monkeypatch.setenv("LORAFACTORY_WORKERS", '{"legacy":"test-legacy-token"}')
    centre = create_app(tmp_path / "centre", schedule=False).state.store
    records = {}
    with ExitStack() as stack:
        for name in ("alice", "bob"):
            account = centre.command("user_save", {"name": name})
            token = centre.command("account_issue", {"id": account["id"]})["token"]
            web = stack.enter_context(
                TestClient(
                    create_app(centre.root, schedule=False, portal=True),
                    base_url="http://localhost:8999",
                )
            )
            web.post("/account/login", json={"token": token}).raise_for_status()
            agent = stack.enter_context(TestClient(worker_app(centre, 8790)))
            uid = name + "-worker"
            grant = agent.post(
                "/device/authorize", json={"identity": uid, "name": name}
            ).json()
            centre.command(
                "device_approve", {"code": grant["user_code"], "user_id": account["id"]}
            )
            secret = agent.post(
                "/device/token", json={"device_code": grant["device_code"]}
            ).json()["access_token"]
            agent.headers["Authorization"] = "Bearer " + secret
            worker = Store(tmp_path / name)
            assert not poll(agent, uid, worker)
            records[name] = dict(
                web=web,
                agent=agent,
                machine=uid,
                worker=worker,
                user=account,
                token=token,
            )
        yield centre, records["alice"], records["bob"]


def mcp(member, action, params):
    response = member["web"].post(
        "/mcp",
        headers={
            "Authorization": "Bearer " + member["token"],
            "Accept": "application/json, text/event-stream",
        },
        json={
            "jsonrpc": "2.0",
            "method": "tools/call",
            "id": 1,
            "params": {"name": action, "arguments": {"params": params}},
        },
    )
    response.raise_for_status()
    return response.json()["result"]


def test_no_implicit_local_execution_and_no_foreign_worker(users):
    centre, alice, bob = users
    web = alice["web"]
    seen = web.get("/api/state").json()
    assert [w["id"] for w in seen["workers"]] == [alice["machine"]]
    assert "campaign_submit" not in seen["actions"]
    for action, p in [
        ("factory_launch", {"target_ids": ["base"]}),
        ("benchmark_launch", {"id": "exp"}),
        ("experiment_control", {"id": "exp", "action": "clone"}),
        ("benchmark_probe", {"base_id": "base", "adapter_id": "adapter"}),
        (
            "campaign_submit",
            {"name": "x", "entries": [], "job_budget": 1, "digest": "x"},
        ),
        (
            "recover_training",
            {"id": "job", "step": 1, "digest": "x", "mode": "restart"},
        ),
        ("remote_inventory", {"worker_id": bob["machine"]}),
        (
            "remote_preview",
            {
                "worker_id": alice["machine"],
                "operation": "engine_install",
                "params": {},
            },
        ),
        (
            "remote_preview",
            {
                "worker_id": alice["machine"],
                "operation": "runtime_retire",
                "params": {"id": "x"},
            },
        ),
    ]:
        assert web.post("/api/" + action, json=p).status_code == 403, action
    for target in ("local", "legacy", bob["machine"]):
        body = dict(
            worker_id=target,
            operation="factory_preview",
            params={"target_ids": []},
            role="admin",
            actor="owner",
        )
        assert web.post("/api/remote_preview", json=body).status_code == 403
    read = mcp(alice, "workers", {})
    assert not read["isError"], read
    assert [w["id"] for w in read["structuredContent"]["workers"]] == [alice["machine"]]
    assert mcp(alice, "benchmark_launch", {"id": "exp"})["isError"]
    assert mcp(alice, "remote_inventory", {"worker_id": bob["machine"]})["isError"]
    assert not centre.jobs()


def test_members_can_only_see_control_and_receive_their_own_jobs(users):
    centre, alice, bob = users
    source = centre.imports / "model"
    source.mkdir()
    (source / "config.json").write_text("{}", encoding="utf-8")
    base = Catalog(centre).import_local(str(source), "model")
    body = {
        "worker_id": "auto",
        "operation": "factory_preview",
        "params": {"target_ids": [base["id"]], "preset": {"trainer": "cpu_reference"}},
    }
    preview = alice["web"].post("/api/remote_preview", json=body).json()
    assert list(preview["candidates"]) == [alice["machine"]]
    queued = (
        alice["web"]
        .post("/api/remote_execute", json={**body, "digest": preview["digest"]})
        .json()
    )
    assert (
        queued["worker"] == alice["machine"]
        and queued["actor"] == "user:" + alice["user"]["id"]
    )
    assert bob["web"].get("/api/state").json()["jobs"] == []
    assert bob["web"].post("/api/job", json={"id": queued["id"]}).status_code == 403
    assert (
        bob["web"]
        .post("/api/control", json={"id": queued["id"], "action": "cancel"})
        .status_code
        == 403
    )
    assert not bob["web"].post("/api/events", json={}).json()["items"]
    assert not poll(bob["agent"], bob["machine"], bob["worker"])
    centre.command("device_revoke", {"identity": alice["machine"]})
    assert centre.job(queued["id"])["status"] == "cancelled"
    assert (
        alice["web"]
        .post("/api/control", json={"id": queued["id"], "action": "retry"})
        .status_code
        == 403
    )
    assert alice["agent"].post("/worker/alice-worker/claim", json={}).status_code == 403


def test_local_staging_review_and_rejection_never_release_private_adapters(users):
    centre, alice, bob = users
    submission = centre.enqueue("factory_train", {"plan": {"method": "direct_sft"}})
    job = runner.claim(centre)
    producer = Store(centre.root)
    producer.lease = (job["id"], job["attempt"])
    path = centre.imports / "adapter"
    path.mkdir()
    (path / "adapter_config.json").write_text("{}", encoding="utf-8")
    asset = Catalog(producer).import_local(str(path), "adapter")
    output = asset["id"]
    assert not Catalog(centre).list_assets()
    assert runner.finish(centre, job, "succeeded", {"asset": asset})
    assert approvals.status(centre, "adapter", output) == "pending"
    assert centre.command("approval_list", {})["items"][0]["job_id"] == submission["id"]
    candidate = {"kind": "adapter", "output_id": output}
    for who in (alice, bob):
        assert who["web"].post("/api/approval_get", json=candidate).status_code >= 400
        assert (
            who["web"].post("/api/catalog_get", json={"id": output}).status_code >= 400
        )
        assert (
            who["web"]
            .post(
                "/api/approval_decide",
                json={"items": [candidate], "decision": "approved"},
            )
            .status_code
            == 403
        )
    centre.command(
        "approval_decide",
        {"items": [candidate], "decision": "rejected", "reason": "Quality review"},
    )
    assert not centre.command("catalog_list", {})["assets"]
    assert approvals.status(centre, "adapter", output) == "rejected"
    with pytest.raises(ValueError):
        centre.command(
            "publication_preview", {"asset_id": output, "repo_id": "local/check"}
        )
    with pytest.raises(PermissionError):
        centre.command("approval_list", {}, actor="mcp", scopes=("read",))


def test_user_deactivation_cannot_leave_runnable_assignments(users):
    centre, alice, _ = users
    assert not mcp(alice, "approval_list", {})["isError"]
    centre.command("user_disable", {"id": alice["user"]["id"]})
    assert alice["web"].get("/api/state").status_code == 401
    assert alice["agent"].post("/worker/alice-worker/claim", json={}).status_code == 403
    assert (
        alice["web"]
        .post("/mcp", headers={"authorization": "Bearer " + alice["token"]}, json={})
        .status_code
        == 401
    )
