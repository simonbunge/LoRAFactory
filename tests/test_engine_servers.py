"""Exercise actual owner, HTTP/MCP, subprocess, port and lease behavior.

Only the command launched by Popen is replaced. The stand-in speaks the tiny
subset of llama.cpp's HTTP API needed for readiness, with no model downloads.
"""

import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest
from fastapi.testclient import TestClient

from lorafactory import engine_installs, engines
from lorafactory.catalog import Catalog
from lorafactory.main import create_app
from lorafactory.runner import claim, finish
from lorafactory.store import Conflict, Store

STAND_IN = """
import http.server, json, os, sys
host = sys.argv[sys.argv.index('--host') + 1]
port = int(sys.argv[sys.argv.index('--port') + 1])
assert 'LF_CREDENTIAL_TEST' not in os.environ
assert os.environ['HF_HUB_OFFLINE'] == '1'
print('starting test listener Bearer test-log-token', flush=True)
class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({'data': [{'id': sys.argv[1]}]}).encode()
        self.send_response(200)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)
http.server.HTTPServer((host,port), Handler).serve_forever()
"""


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    app = create_app(tmp_path / "workspace", False, "token", ["read", "write", "run"])
    store = app.state.store
    source = tmp_path / "tiny model.gguf"
    source.write_bytes(b"local-test-model")
    model = Catalog(store).import_local(str(source), "model")
    directory = store.root / "engines" / "llama-cpp" / "b1" / "cpu"
    directory.mkdir(parents=True)
    binary = directory / "llama-server"
    binary.write_bytes(b"test-only")
    system, architecture = engine_installs._host()
    install = store.put(
        "engine_installation",
        dict(
            engine="llama.cpp",
            tag="b1",
            target="cpu",
            status="verified",
            directory=str(directory),
            executable=str(binary),
            system=system,
            architecture=architecture,
            fingerprint=engine_installs._fingerprint(directory, "llama.cpp"),
        ),
    )
    p = dict(
        name="Local",
        installation_id=install["id"],
        model_id=model["id"],
        port=free_port(),
    )
    stub = SimpleNamespace(name="lf-base", children=[])

    def launch(argv, **kwargs):
        assert argv[0] == str(binary)
        assert not kwargs.get("shell")
        command = [sys.executable, "-I", "-u", "-c", STAND_IN, stub.name, *argv[1:]]
        child = subprocess.Popen(command, **kwargs)
        stub.children.append(child)
        return child

    monkeypatch.setenv("LF_CREDENTIAL_TEST", "test-private-value")
    monkeypatch.setattr(
        engines,
        "subprocess",
        SimpleNamespace(
            Popen=launch,
            TimeoutExpired=subprocess.TimeoutExpired,
            DEVNULL=subprocess.DEVNULL,
            STDOUT=subprocess.STDOUT,
            CREATE_NEW_PROCESS_GROUP=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        ),
    )
    try:
        yield app, store, p, stub
    finally:
        engines.shutdown(store)
        for child in stub.children:
            if child.poll() is None:
                child.kill()
                child.wait(timeout=5)


def wait_for(store, uid, status):
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline:
        current = store.get(uid)
        if current["status"] == status:
            return current
        if current["status"] == "failed":
            break
        time.sleep(0.05)
    pytest.fail(str((current, store.command("engine_logs", {"id": uid}))))


def save(store, params):
    review = store.command("engine_preview", params)
    return store.command("engine_save", {**params, "digest": review["digest"]})


def start(store, params):
    server = save(store, params)
    store.command("engine_start", {"id": server["id"], "digest": server["plan_digest"]})
    return server


def test_mcp_and_web_share_profile_and_owner_lifetime(workspace):
    app, store, p, stub = workspace
    with TestClient(app, base_url="http://localhost:8790") as web:

        def mcp(name, params):
            response = web.post(
                "/mcp",
                headers={
                    "Authorization": "Bearer token",
                    "Accept": "application/json, text/event-stream",
                },
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": name, "arguments": {"params": params}},
                },
            )
            result = response.json()["result"]
            assert not result["isError"], result
            return result["structuredContent"]

        assert web.post("/api/engine_list", json={}).status_code == 403
        web.get("/").raise_for_status()
        preview = mcp("engine_preview", p)
        assert preview == web.post("/api/engine_preview", json=p).json()
        assert not store.list("engine_server") and not stub.children
        assert not (store.root / "engines" / "instances").exists()
        assert (
            web.post("/api/engine_save", json={**p, "digest": "stale"}).status_code
            == 409
        )
        assert (
            web.post(
                "/api/engine_preview", json={**p, "port": str(p["port"])}
            ).status_code
            == 400
        )
        params = {**p, "digest": preview["digest"]}
        response = web.post(
            "/api/engine_save", json=params, headers={"Idempotency-Key": "save"}
        )
        assert response.is_success, response.text
        server = response.json()
        assert (
            server
            == web.post(
                "/api/engine_save", json=params, headers={"Idempotency-Key": "save"}
            ).json()
        )
        uid = server["id"]
        assert mcp("engine_list", {})["servers"] == [server]
        args = dict(id=uid, digest=server["plan_digest"])
        assert mcp("engine_start", args)["status"] == "starting"
        first = wait_for(store, uid, "running")
        assert first["models"] == ["lf-base"]
        assert (
            web.post("/api/engine_list", json={}).json()["servers"][0]["pid"]
            == first["pid"]
        )
        log = mcp("engine_logs", {"id": uid})["text"]
        assert "starting test listener" in log and "test-log-token" not in log
        assert "test-private-value" not in log
        with pytest.raises(ValueError, match="leased"):
            Catalog(store).evict(p["model_id"])
        assert web.post("/api/engine_delete", json={"id": uid}).status_code == 409
        assert web.post("/api/engine_start", json=args).status_code == 409
        before = engines.server_binding(store, uid)
        assert web.post("/api/engine_restart", json=args).is_success
        second = wait_for(store, uid, "running")
        assert first["instance_id"] != second["instance_id"]
        assert stub.children[0].poll() is not None
        with pytest.raises(ValueError, match="Frozen server"):
            engines.infer(store, before, "stale")
    assert stub.children[-1].poll() is not None
    assert Store(store.root).get(uid)["status"] == "stopped"
    Catalog(store).evict(p["model_id"])


def test_busy_trial_blocks_stop_and_release_is_guarded(workspace):
    _, store, p, _ = workspace
    server = start(store, p)
    uid = server["id"]
    wait_for(store, uid, "running")
    args = {"id": uid}
    for action in ("benchmark_trial", "benchmark_probe"):
        store.enqueue(action, {"engine_id": "server:" + uid, "experiment_id": "test"})
        job = claim(store)
        with pytest.raises(Conflict, match="benchmark"):
            store.command("engine_stop", args)
        finish(store, job, "succeeded")
    assert store.command("engine_stop", args)["status"] == "stopped"
    item = {"id": p["installation_id"]}
    preview = store.command("engine_uninstall_preview", item)
    assert preview["blocked"] and preview["server_ids"] == [uid]
    with pytest.raises(Conflict):
        store.command("engine_uninstall", {**item, "digest": preview["digest"]})
    store.command("engine_delete", args)
    with pytest.raises(Conflict):
        store.command("engine_uninstall", {**item, "digest": preview["digest"]})
    preview = store.command("engine_uninstall_preview", item)
    assert not preview["blocked"]
    with pytest.raises(PermissionError):
        store.command(
            "engine_uninstall",
            {**item, "digest": preview["digest"]},
            "mcp",
            ["run", "delete"],
        )
    store.command("engine_uninstall", {**item, "digest": preview["digest"]})
    assert not Path(preview["directory"]).exists()
    assert not store.command("engine_list", {})["installations"]
    assert Catalog(store).get_asset(p["model_id"])["replica"]["status"] == "verified"


def test_port_collision_stale_configuration_and_changed_binary(workspace):
    _, store, p, stub = workspace
    server = save(store, p)
    args = dict(id=server["id"], digest=server["plan_digest"])
    with pytest.raises(Conflict, match="unique"):
        save(store, {**p, "name": "LOCAL"})
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", p["port"]))
        sock.listen()
        with pytest.raises(ValueError, match="unavailable"):
            store.command("engine_start", args)
        with pytest.raises(ValueError, match="unavailable"):
            store.command("engine_preview", {**p, "id": server["id"]})
    saved = save(store, {**p, "id": server["id"], "name": "New name"})
    with pytest.raises(Conflict):
        store.command("engine_start", args)
    Path(server["argv"][0]).write_bytes(b"mutated")
    with pytest.raises(ValueError, match="changed"):
        store.command("engine_start", {**args, "digest": saved["plan_digest"]})
    assert not stub.children


def test_identity_failure_stops_process_and_releases_replica(workspace):
    _, store, p, stub = workspace
    stub.name = "different-model"
    server = start(store, p)
    failed = wait_for(store, server["id"], "failed")
    assert "base model" in failed["error"]
    assert stub.children[0].poll() is not None
    Catalog(store).evict(p["model_id"])


def test_unexpected_exit_and_unrelated_pid_recovery(workspace):
    _, store, p, stub = workspace
    uid = start(store, p)["id"]
    running = wait_for(store, uid, "running")
    stub.children[0].kill()
    assert "unexpectedly" in wait_for(store, uid, "failed")["error"]
    # A PID may have been reused. Even a matching timestamp is insufficient
    # without the unique marker in that process's environment.
    unrelated = psutil.Process(os.getpid())
    store.put(
        "engine_server",
        dict(running, pid=unrelated.pid, pid_started=unrelated.create_time()),
        uid,
    )
    engines.reconcile(store)
    assert store.get(uid)["status"] == "failed" and unrelated.is_running()
    Catalog(store).evict(p["model_id"])


@pytest.mark.parametrize("target", ["cuda", "metal", "cpu"])
def test_vllm_device_must_match_requested_platform(tmp_path, monkeypatch, target):
    server = dict(engine="vllm", directory=str(tmp_path), target=target)
    response = SimpleNamespace(
        returncode=0, stdout="LF_DEVICE=other Platform", stderr=""
    )

    def probe(argv, **kw):
        assert Path(argv[0]).is_relative_to(tmp_path)
        assert argv[-1] == target
        assert kw["env"] == {"HF_HUB_OFFLINE": "1"}
        return response

    monkeypatch.setattr(engines.subprocess, "run", probe)
    env = {"HF_HUB_OFFLINE": "1"}
    with pytest.raises(ValueError, match=target):
        engines._device(server, env)
    response.stdout = f"LF_DEVICE={target} SelectedPlatform"
    assert engines._device(server, env) == f"{target} SelectedPlatform"
    response.returncode = 1
    with pytest.raises(ValueError, match=target):
        engines._device(server, env)
