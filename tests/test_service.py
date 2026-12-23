import pytest
from fastapi.testclient import TestClient

from lorafactory.main import create_app, owner
from lorafactory.runner import claim, finish, reconcile, run_once
from lorafactory.store import Conflict, Store


def test_attempts(tmp_path):
    store = Store(tmp_path)
    job = store.command("worker_probe", {"worker_id": "local"}, key="unique")
    assert store.command("worker_probe", {"worker_id": "local"}, key="unique") == job
    with pytest.raises(Conflict):
        store.command("worker_probe", {}, key="unique")
    with pytest.raises(PermissionError):
        store.command("worker_probe", {}, "mcp", ["read"])
    child = store.enqueue("worker_probe", {}, [job["id"]])
    a = claim(store)
    assert not claim(store)
    restored = Store(tmp_path)
    reconcile(restored, True)
    assert not claim(restored)
    assert restored.job(child["id"])["status"] == "blocked"
    restored.call("control", {"id": job["id"], "action": "retry"})
    assert not finish(store, a, "succeeded", {})
    assert run_once(restored)["status"] == "succeeded"
    assert run_once(restored)["id"] == child["id"]
    assert len(restored.call("job", {"id": job["id"]})["attempts"]) == 2
    with owner(store), pytest.raises(RuntimeError), owner(restored):
        pass


def test_runtime(tmp_path):
    s = Store(tmp_path)
    p = {"id": "scorer-v1"}
    preview = s.call("runtime_preview", p)
    assert not s.jobs()
    ids = []
    for _ in range(2):
        s.call("runtime_install", dict(p, digest=preview["digest"]))
        result = run_once(s)
        assert result["status"] == "succeeded", s.events()
        ids.append(result["result"]["id"])
    (tmp_path / "installations" / ids[-1] / "scorer.py").write_text("changed")
    s.call("runtime_probe", {"id": ids[-1]})
    assert run_once(s)["status"] == "failed"
    assert s.get(ids[-1])["log"] and s.get(ids[-1])["recipe"]
    assert s.get(ids[0])["status"] == "verified"


def test_mcp_to_web(tmp_path):
    app = create_app(tmp_path, False, "token", ["read", "run"])
    with TestClient(app, base_url="http://localhost:8790") as c:
        assert c.get("/api/state").status_code == 403
        assert c.post("/mcp").status_code == 401
        h = {
            "Authorization": "Bearer token",
            "Accept": "application/json, text/event-stream",
        }

        def tool(name, p):
            response = c.post(
                "/mcp",
                headers=h,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": name, "arguments": {"params": p}},
                },
            )
            assert response.status_code == 200, response.text
            result = response.json()["result"]
            assert not result["isError"], result
            return result["structuredContent"]

        source = tmp_path / "imports" / "data.jsonl"
        source.write_text("{}")
        p = {"path": str(source), "kind": "dataset"}
        preview = tool("catalog_preview", p)["preview"]
        job = tool(
            "catalog_import", {**p, "expected_digest": preview["manifest"]["digest"]}
        )
    with TestClient(create_app(tmp_path, False)) as web:
        assert web.get("/").status_code == 200
        assert web.get("/api/state").json()["jobs"][0]["id"] == job["id"]
        for action in ["pause", "resume", "cancel", "retry"]:
            assert web.post(
                "/api/control", json={"action": action, "id": job["id"]}
            ).is_success
        assert run_once(app.state.store)["status"] == "succeeded"
        assert (
            web.post("/api/catalog_list", json={}).json()["assets"][0]["kind"]
            == "dataset"
        )
