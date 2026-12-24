"""Persistent server profiles supervised by the single LoRAFactory owner."""

import os
import re
import signal
import subprocess
import threading
import time
import uuid
from pathlib import Path

import httpx
import psutil

from . import engine_protocol
from .engine_commands import DEFAULTS, HOST, check_port, digest, plan_server
from .runner import stop_child, stop_process_tree
from .runtimes import VENV_PYTHON, _platform_environment
from .store import Conflict, commands_lock, redact

ACTIONS = {
    "engine_list": "read",
    "engine_preview": "read",
    "engine_save": "write",
    "engine_start": "run",
    "engine_stop": "run",
    "engine_restart": "run",
    "engine_delete": "delete",
    "engine_logs": "read",
    "engine_uninstall_preview": "read",
    "engine_uninstall": "admin",
}
ACTIVE = ("starting", "running")
# Only the local owner has process handles. Benchmark workers validate a durable
# identity via the database and the OS, without starting another supervisor.
_children = {}
_START_TIMEOUT = 600

# vLLM-Metal advertises a CPU PyTorch compatibility layer. Check the actual
# selected platform plugin and its accelerator before any model is loaded.
_VLLM_PLATFORM = """
import sys
from vllm.platforms import current_platform as platform

target = sys.argv[1]
plugin = type(platform).__module__.split('.')[0]
if target == 'metal':
    supported = plugin == 'vllm_metal' and platform.is_available()
elif target == 'cuda':
    import torch
    supported = platform.is_cuda() and torch.cuda.is_available()
else:
    supported = target == 'cpu' and plugin == 'vllm' and platform.is_cpu()
if not supported:
    raise SystemExit(f'Expected {target} but vLLM selected {type(platform).__name__} or its device is unavailable')
print('LF_DEVICE=' + target + ' ' + type(platform).__name__)
"""


def _path(store, server):
    path = store.root / "engines" / "instances" / server["id"]
    if not re.fullmatch("[0-9a-f]{32}", server["id"]) or path.resolve() != path:
        raise ValueError("Invalid managed server directory")
    return path


def _log_path(store, server):
    instance = server.get("instance_id")
    if not instance or not re.fullmatch("[0-9a-f]{32}", instance):
        raise ValueError("Missing managed server instance")
    return _path(store, server) / (instance + ".log")


def _tail(store, server, limit=16384):
    if not server.get("instance_id"):
        return ""
    path = _log_path(store, server)
    if path.is_symlink():
        raise ValueError("Refusing to read a linked server log")
    if not path.is_file():
        return ""
    with path.open("rb") as f:
        f.seek(max(0, path.stat().st_size - limit))
        return redact(f.read().decode("utf-8", errors="replace"))


def _env(server, root):
    binary = Path(server["argv"][0])
    env = {
        **_platform_environment(),
        **{
            k: os.environ[k]
            for k in (
                "CUDA_VISIBLE_DEVICES",
                "HIP_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES",
                "LANG",
                "LD_LIBRARY_PATH",
                "CUDA_HOME",
                "CUDA_PATH",
            )
            if k in os.environ
        },
        "PATH": os.pathsep.join((str(binary.parent), os.environ.get("PATH", ""))),
        "HOME": str(root / "home"),
        "XDG_CACHE_HOME": str(root / "cache"),
        "HF_HOME": str(root / "cache" / "hub"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "HF_HUB_DISABLE_IMPLICIT_TOKEN": "1",
        "VLLM_NO_USAGE_STATS": "1",
        "DO_NOT_TRACK": "1",
        "VLLM_HOST_IP": HOST,
        "PYTHONUTF8": "1",
        "PYTHONUNBUFFERED": "1",
        "PYTHONNOUSERSITE": "1",
        "LORAFACTORY_ENGINE_INSTANCE": server["instance_id"],
    }
    if os.name == "nt":
        env.update(
            USERPROFILE=env["HOME"],
            LOCALAPPDATA=env["XDG_CACHE_HOME"],
            APPDATA=env["XDG_CACHE_HOME"],
        )
    if server["engine"] == "vllm":
        env["VIRTUAL_ENV"] = str(binary.parent.parent)
    return env


def _device(server, env):
    target = server["target"]
    if server["engine"] == "vllm":
        python = Path(server["directory"]) / "env" / VENV_PYTHON
        result = subprocess.run(
            [str(python), "-I", "-c", _VLLM_PLATFORM, target],
            cwd=server["directory"],
            env=env,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=120,
        )
        marker = "LF_DEVICE=" + target + " "
        reported = next(
            (line for line in result.stdout.splitlines() if line.startswith(marker)),
            None,
        )
        if result.returncode or not reported:
            reason = (result.stderr or result.stdout).strip()[-450:]
            raise ValueError(
                f"Cannot verify the requested vLLM {target} platform. {reason}"
            )
        return reported.removeprefix("LF_DEVICE=")
    if target == "cpu":
        return "CPU"
    # A CPU fallback can otherwise look like a successful GPU launch.
    result = subprocess.run(
        [server["argv"][0], "--list-devices"],
        cwd=server["directory"],
        env=env,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    pattern = {
        "metal": r"(?:MTL|Metal)",
        "vulkan": "Vulkan",
        "cuda12": "CUDA",
        "cuda13": "CUDA",
    }[target]
    device = next(
        (
            line.strip()
            for line in (result.stdout + "\n" + result.stderr).splitlines()
            if re.match(r"^\s*" + pattern + r"\d*:", line, re.I)
        ),
        None,
    )
    if result.returncode or not device:
        raise ValueError(
            f"llama-server --list-devices could not verify a {target} device for this release"
        )
    return device


def _identity(server):
    pid = server.get("pid")
    if not pid:
        raise ValueError("Server has no active process")
    try:
        process = psutil.Process(pid)
        if process.create_time() != server["pid_started"] or not process.is_running():
            raise ValueError("Engine process identity changed")
        return process
    except psutil.Error as exc:
        raise ValueError("Managed process is unavailable") from exc


def _check_listener(server):
    process = _identity(server)
    try:
        for current in [process, *process.children(recursive=True)]:
            try:
                if any(
                    c.status == psutil.CONN_LISTEN
                    and c.laddr.ip == HOST
                    and c.laddr.port == server["port"]
                    for c in current.net_connections("tcp")
                ):
                    return
            except psutil.NoSuchProcess:
                continue
    except psutil.Error as exc:
        raise ValueError("Cannot verify the engine process's listening port") from exc
    raise ValueError(
        "The reviewed process does not own the configured loopback listener"
    )


def _terminate(child):
    if os.name == "nt":
        stop_child(child)
        return
    try:
        if child.poll() is not None:
            return
        if os.getpgid(child.pid) != child.pid:
            stop_child(child)
            return
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    child.wait(timeout=5)


def _leases(store, server, acquire):
    with store.db(True) as db:
        owner = "engine:" + server["id"]
        if acquire:
            for key in ("model_replica", "adapter_replica"):
                replica = server[key]
                if not replica:
                    continue
                if not db.execute(
                    "SELECT 1 FROM catalog_replicas WHERE id=? AND status='verified'",
                    (replica,),
                ).fetchone():
                    raise ValueError("The reviewed replica is no longer available")
                db.execute("INSERT INTO catalog_leases VALUES (?,?)", (replica, owner))
        else:
            db.execute("DELETE FROM catalog_leases WHERE owner=?", (owner,))


def _save(store, server, **changes):
    return store.put(
        "engine_server", {**server, **changes, "updated": time.time()}, server["id"]
    )


def _finish(store, server, error=None):
    _children.pop((store.root, server["id"]), None)
    _leases(store, server, False)
    return _save(
        store,
        server,
        status="failed" if error else "stopped",
        error=redact(error) if error else None,
        pid=None,
        pid_started=None,
    )


def _watch(store, server, child):
    """Check startup asynchronously. A late exit cannot invalidate a restarted server."""
    key = (store.root, server["id"])
    deadline = time.monotonic() + _START_TIMEOUT
    reason = "Waiting for the server to load the model"
    while child.poll() is None and time.monotonic() < deadline:
        try:
            _check_listener(server)
            models = engine_protocol.ready(server)
            with commands_lock:
                if _children.get(key) is not child:
                    return
                server = _save(
                    store, server, status="running", models=models, ready_at=time.time()
                )
            break
        except engine_protocol.IdentityError as exc:
            with commands_lock:
                if _children.get(key) is child:
                    _terminate(child)
                    _finish(store, server, str(exc))
            return
        except (ValueError, OSError, httpx.HTTPError) as exc:
            reason = str(exc)
            time.sleep(0.35)
    else:
        with commands_lock:
            if _children.get(key) is child:
                if child.poll() is None:
                    _terminate(child)
                    error = f"Server startup timed out. {reason}"
                else:
                    error = f"Server exited during startup (exit {child.returncode}). See the server log."
                _finish(store, server, error)
        return
    code = child.wait()
    with commands_lock:
        if _children.get(key) is child:
            _finish(
                store,
                server,
                f"Server exited unexpectedly (exit {code}). See the server log.",
            )


def _busy(store, server):
    with store.db() as db:
        return bool(
            db.execute(
                """SELECT 1 FROM jobs
               WHERE status='running' AND action IN ('benchmark_trial','benchmark_probe')
               AND json_extract(payload, '$.engine_id')=? LIMIT 1""",
                ("server:" + server["id"],),
            ).fetchone()
        )


def _stop(store, server, force=False):
    if server["status"] not in ACTIVE:
        return server
    if not force and _busy(store, server):
        raise Conflict("A live benchmark is using this server. Stop the trial first.")
    child = _children.get((store.root, server["id"]))
    if child is None or child.pid != server["pid"]:
        raise Conflict("Only the workspace owner can stop this server")
    _terminate(child)
    return _finish(store, server)


def _start(store, server, expected, restart):
    if server["status"] in ACTIVE and not restart:
        raise Conflict("This server is already active")
    # Rebuild from the saved catalogue references. Never run an argv supplied by a client.
    plan = plan_server(store, server)
    if expected != server["plan_digest"] or digest(plan) != expected:
        raise Conflict("Server inputs or installation changed. Preview and save again.")
    if restart:
        _stop(store, server)
    check_port(server["port"])
    server = {
        **server,
        **plan,
        "instance_id": uuid.uuid4().hex,
        "models": [],
        "ready_at": None,
        "pid": None,
        "pid_started": None,
        "error": None,
        "status": "starting",
        "started_at": time.time(),
    }
    root = _path(store, server)
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name in ("home", "cache"):
        directory = root / name
        if directory.is_symlink():
            raise ValueError("Invalid server runtime directory")
        directory.mkdir(exist_ok=True)
    env = _env(server, root)
    child = None
    _leases(store, server, True)
    try:
        with _log_path(store, server).open("xb") as log:
            log.write((server["command"] + "\n").encode())
            log.flush()
            server["device"] = _device(server, env)
            group = (
                {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
                if os.name == "nt"
                else {"start_new_session": True}
            )
            child = subprocess.Popen(
                plan["argv"],
                cwd=plan["directory"],
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                **group,
            )
        server = _save(
            store,
            server,
            pid=child.pid,
            pid_started=psutil.Process(child.pid).create_time(),
        )
        _children[(store.root, server["id"])] = child
        threading.Thread(
            target=_watch,
            args=(store, server, child),
            daemon=True,
            name=f"engine-{server['id'][:8]}",
        ).start()
        return server
    except Exception as exc:
        if child is not None:
            _terminate(child)
        _finish(store, server, str(exc))
        raise ValueError(f"Unable to launch {server['name']}. {exc}") from exc


def shutdown(store):
    with commands_lock:
        for server in store.list("engine_server"):
            if (store.root, server["id"]) in _children:
                _stop(store, server, force=True)


def reconcile(store):
    """After a crash, stop only an identified old instance. Never adopt an arbitrary listener."""
    with commands_lock:
        for server in store.list("engine_server"):
            if server["status"] not in ACTIVE:
                continue
            try:
                process = _identity(server)
            except ValueError:
                process = None
            if process is not None:
                try:
                    if (
                        process.environ().get("LORAFACTORY_ENGINE_INSTANCE")
                        == server["instance_id"]
                    ):
                        stop_process_tree(process)
                except psutil.NoSuchProcess:
                    pass
                except (psutil.Error, RuntimeError) as exc:
                    # Keep the lease. Another start or uninstall must not race
                    # a still-live process we cannot identify or stop safely.
                    _save(
                        store,
                        server,
                        error=redact(f"Cannot reconcile the old engine process. {exc}"),
                    )
                    continue
            _finish(
                store,
                server,
                "Workspace owner was interrupted. Review the server and start it again.",
            )
        with store.db(True) as db:
            if db.execute(
                "SELECT 1 FROM sqlite_master WHERE name='catalog_leases'"
            ).fetchone():
                db.execute("""DELETE FROM catalog_leases WHERE owner LIKE 'engine:%'
                              AND owner NOT IN (
                                SELECT 'engine:' || id FROM records WHERE kind='engine_server'
                                AND json_extract(data,'$.status') IN ('running','starting')
                              )""")


def _uninstall(store, uid):
    item = store.get(uid, "engine_installation")
    refs = [r["id"] for r in store.list("engine_server") if r["installation_id"] == uid]
    reason = None
    if refs:
        reason = "Stop and remove all server profiles for this installation first."
    elif item["status"] not in ("failed", "verified"):
        reason = f"Cannot uninstall a {item['status']} installation."
    data = dict(
        directory=item["directory"],
        server_ids=refs,
        blocked=bool(reason),
        reason=reason,
    )
    return {**data, "digest": digest([item, data])}


def _preview(store, p):
    current = store.get(p["id"], "engine_server") if p.get("id") else None
    if current and current["status"] in ACTIVE:
        raise Conflict("Stop the server before editing its configuration")
    plan = plan_server(store, p)
    for server in store.list("engine_server"):
        if server["id"] != p.get("id"):
            if plan["name"].casefold() == server["name"].casefold():
                raise Conflict("Choose a unique server name")
            if plan["port"] == server["port"] and server["status"] in ACTIVE:
                raise Conflict("Another managed server is using this port")
    check_port(plan["port"])
    return dict(
        plan=plan,
        digest=digest(
            [current and current["id"], current and current["plan_digest"], plan]
        ),
    )


def handle(store, action, p):
    if action == "engine_list":
        return dict(
            root=str(store.root / "engines"),
            defaults=DEFAULTS,
            installations=[
                r for r in store.list("engine_installation") if r["status"] != "retired"
            ],
            servers=store.list("engine_server"),
        )
    if action == "engine_logs":
        server = store.get(p["id"], "engine_server")
        return dict(text=_tail(store, server), status=server["status"])
    if action == "engine_preview":
        return _preview(store, p)
    if action == "engine_uninstall_preview":
        return _uninstall(store, p["id"])
    with commands_lock:
        if action == "engine_uninstall":
            from .engine_installs import remove_installation

            review = _uninstall(store, p["id"])
            if review["blocked"] or p["digest"] != review["digest"]:
                raise Conflict(review["reason"] or "Refresh the removal preview")
            return remove_installation(store, p["id"])
        if action == "engine_save":
            review = _preview(store, p)
            if p["digest"] != review["digest"]:
                raise Conflict("Launch preview changed. Review the command again.")
            plan = review["plan"]
            return store.put(
                "engine_server",
                dict(
                    **plan,
                    status="stopped",
                    pid=None,
                    error=None,
                    plan_digest=digest(plan),
                ),
                p.get("id"),
            )
        server = store.get(p["id"], "engine_server")
        if action in ("engine_start", "engine_restart"):
            return _start(store, server, p["digest"], action == "engine_restart")
        if action == "engine_stop":
            return _stop(store, server)
        if action == "engine_delete":
            if server["status"] in ACTIVE:
                raise Conflict("Stop the server before removing the profile")
            store.delete(server["id"])
            return server
    raise ValueError("Unknown server action")


def _binding(server):
    return dict(
        server_id=server["id"],
        **{
            k: server[k]
            for k in (
                "instance_id",
                "engine",
                "name",
                "endpoint",
                "model_id",
                "model_digest",
                "adapter_id",
                "adapter_digest",
                "installation_id",
                "fingerprint",
                "tag",
                "plan_digest",
                "model_alias",
                "adapter_alias",
                "target",
                "command",
                "device",
            )
        },
    )


def server_binding(store, server_id):
    server = store.get(server_id, "engine_server")
    if server["status"] != "running":
        raise ValueError(f"Managed server {server['name']} is {server['status']}")
    if digest(plan_server(store, server, verify=False)) != server["plan_digest"]:
        raise ValueError("Server configuration or catalogue binding changed")
    _check_listener(server)
    try:
        engine_protocol.ready(server)
    except httpx.HTTPError as exc:
        raise ValueError(f"Server health check failed. {exc}") from exc
    return _binding(server)


def infer(
    store, binding, prompt, *, adapter_id=None, max_new_tokens=16, seed=42, timeout=120
):
    def check():
        server = store.get(binding["server_id"], "engine_server")
        if server["status"] != "running" or _binding(server) != binding:
            raise ValueError("Frozen server instance changed or stopped")
        _check_listener(server)

    check()
    result = engine_protocol.complete(
        binding,
        prompt,
        adapter_id=adapter_id,
        max_new_tokens=max_new_tokens,
        seed=seed,
        timeout=timeout,
    )
    check()
    return result
