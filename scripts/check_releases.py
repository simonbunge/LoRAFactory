"""Install each wheel in a fresh local environment and check its entry points."""

import argparse
import http.cookiejar
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from build_releases import ROOT, inspect_wheel, project

from lorafactory.runner import stop_child


def run(args, **options):
    return subprocess.run(args, check=True, text=True, **options)


def check_training(imports, api, remote):
    """Exercise the actual queue and review boundary through the installed wheels."""

    def import_asset(kind, path):
        params = {"path": str(path), "kind": kind}
        review = api("catalog_preview", params)["preview"]
        params["expected_digest"] = review["manifest"]["digest"]
        job = api("catalog_import", params)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            state = api("job", {"id": job["id"]})["job"]
            if state["status"] == "succeeded":
                return state["result"]["asset"]["id"]
            if state["status"] in ("failed", "cancelled"):
                raise RuntimeError(state["error"] or state["message"])
            time.sleep(0.1)
        raise TimeoutError(f"Installed server did not import {kind}")

    source = imports / "training.jsonl"
    source.write_text(
        "\n".join(
            json.dumps({"prompt": "question " + word, "completion": "yes"})
            for word in ("one", "two", "three")
        ),
        encoding="utf-8",
    )
    base = import_asset("model", imports / "base")
    selection = {"dataset_id": import_asset("dataset", source)}
    inspection = api("data_inspect", selection)
    prepared = api(
        "data_prepare", {**selection, "expected_digest": inspection["digest"]}
    )["data"]
    mix = api("mix_create", {"items": [{"data_id": prepared["id"]}], "draws": 3})["mix"]
    params = {
        "target_ids": [base],
        "mix_id": mix["id"],
        "preset": {"trainer": "cpu_reference", "steps": 1, "save_steps": 1},
    }
    plan = remote("factory_preview", params)["response"]["plan"]
    assert plan["rows"][0]["eligible"], plan["rows"][0]["reasons"]
    result = remote("factory_launch", {**params, "expected_digest": plan["digest"]})
    assert (
        len(result["children"]) == 1 and result["children"][0]["status"] == "succeeded"
    )
    assert len(result["assets"]) == 1 and result["checkpoints"]
    adapter = result["assets"][0]["id"]
    pending = api("approval_list", {"status": "pending", "kind": "adapter"})
    assert [item["output_id"] for item in pending["items"]] == [adapter]
    assert all(item["id"] != adapter for item in api("catalog_list", {})["assets"])


def check(directory, offline=False, with_worker_ml=False):
    version = project(ROOT / "pyproject.toml")["version"]
    wheels = {
        "server": directory / "server" / f"lorafactory-{version}-py3-none-any.whl",
        "worker": directory
        / "worker"
        / f"lorafactory_worker-{version}-py3-none-any.whl",
    }
    for kind, wheel in wheels.items():
        inspect_wheel(wheel, kind, version)
    local = ROOT / ".local"
    local.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="release-verify-", dir=local) as tmp:
        folder = Path(tmp)
        commands = {}
        worker_env = os.environ.copy()
        for kind, wheel in wheels.items():
            env = folder / kind
            create = ["uv", "venv", "--python", sys.executable, str(env)]
            if offline:
                create.append("--offline")
            run(create, stdout=subprocess.DEVNULL)
            bin_dir = env / ("Scripts" if os.name == "nt" else "bin")
            python = bin_dir / ("python.exe" if os.name == "nt" else "python")
            requirement = str(wheel) + (
                "[ml]" if kind == "worker" and with_worker_ml else ""
            )
            install = ["uv", "pip", "install", "--python", str(python), requirement]
            if offline:
                install.append("--offline")
            run(install, stdout=subprocess.DEVNULL)
            names = (
                ("lorafactory", "lorafactory-mcp")
                if kind == "server"
                else ("lorafactory-worker",)
            )
            for name in names:
                command = bin_dir / (name + (".exe" if os.name == "nt" else ""))
                commands[name] = command
                run([str(command), "--help"], stdout=subprocess.DEVNULL, cwd=folder)
            code = (
                "import importlib.util; "
                "assert all(importlib.util.find_spec(m) is None for m in "
                "('fastapi', 'mcp', 'uvicorn', 'apscheduler'))"
                if kind == "worker"
                else "import lorafactory.main; assert lorafactory.main.STATIC.joinpath('index.html').is_file()"
            )
            run([str(python), "-I", "-c", code], cwd=folder)
            if kind == "worker" and with_worker_ml:
                # Generate the model using the worker wheel in isolation. The
                # server can import its files without installing any ML stack.
                probe = (
                    "from lorafactory.ml_cli import fixture; "
                    "fixture('data/imports/base')"
                )
                worker_env = dict(
                    os.environ,
                    HF_HUB_OFFLINE="1",
                    TRANSFORMERS_OFFLINE="1",
                    OMP_NUM_THREADS="1",
                    HF_HOME=str(folder / "hf"),
                )
                run(
                    [str(python), "-I", "-c", probe],
                    cwd=folder,
                    env=worker_env,
                    timeout=120,
                )

        # Exercise the two installed distributions together without importing
        # either package from the source checkout.
        identity, token = "release-client", secrets.token_urlsafe(24)
        with socket.socket() as sock, socket.socket() as worker_socket:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
            worker_socket.bind(("127.0.0.1", 0))
            worker_port = worker_socket.getsockname()[1]
        origin = f"http://127.0.0.1:{port}"
        server_env = dict(os.environ, LORAFACTORY_WORKERS=json.dumps({identity: token}))
        worker_env["LORAFACTORY_WORKER_TOKEN"] = token
        server = subprocess.Popen(
            [
                str(commands["lorafactory"]),
                "--port",
                str(port),
                "--worker-port",
                str(worker_port),
                "--data-dir",
                str(folder / "data"),
            ],
            cwd=folder,
            env=server_env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({}),
                urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()),
            )
            for _ in range(100):
                if server.poll() is not None:
                    raise RuntimeError("Installed server exited before becoming ready")
                try:
                    with opener.open(origin + "/", timeout=1) as response:
                        if response.status == 200:
                            break
                except (urllib.error.URLError, OSError):
                    time.sleep(0.1)
            else:
                raise RuntimeError("Installed server did not become ready")

            def api(action, payload):
                request = urllib.request.Request(
                    origin + "/api/" + action,
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                )
                with opener.open(request, timeout=10) as response:
                    return json.load(response)

            worker = [
                str(commands["lorafactory-worker"]),
                identity,
                "--url",
                f"http://127.0.0.1:{worker_port}",
                "--data-dir",
                str(folder / "worker-data"),
                "--once",
            ]
            run(
                worker,
                cwd=folder,
                env=worker_env,
                timeout=30,
                stdout=subprocess.DEVNULL,
            )
            if not any(
                row["id"] == identity and row["status"] == "online"
                for row in api("workers", {})["workers"]
            ):
                raise ValueError("Installed worker did not register")
            job = api("worker_probe", {"worker_id": identity})
            run(
                worker,
                cwd=folder,
                env=worker_env,
                timeout=30,
                stdout=subprocess.DEVNULL,
            )
            completed = api("job", {"id": job["id"]})["job"]
            if (
                completed["status"] != "succeeded"
                or completed["result"]["id"] != identity
            ):
                raise ValueError("Installed worker probe did not complete")

            def remote(operation, params):
                request = {
                    "worker_id": identity,
                    "operation": operation,
                    "params": params,
                }
                plan = api("remote_preview", request)
                assert plan["eligible"], plan["reasons"]
                current = api("remote_execute", dict(request, digest=plan["digest"]))
                run(
                    worker,
                    cwd=folder,
                    env=worker_env,
                    timeout=180
                    if operation in ("factory_preview", "factory_launch")
                    else 60,
                    stdout=subprocess.DEVNULL,
                )
                done = api("job", {"id": current["id"]})["job"]
                if done["status"] != "succeeded":
                    raise ValueError(
                        "Installed worker failed "
                        + operation
                        + " "
                        + str(done["error"])
                    )
                return done["result"]

            recipe = remote("runtime_preview", {"id": "scorer-v1"})["response"]
            remote("runtime_install", {"id": "scorer-v1", "digest": recipe["digest"]})
            inventory = api("remote_inventory", {"worker_id": identity})
            installed = next(
                row for row in inventory["installations"] if row["role"] == "scorer"
            )
            assert installed["status"] == "verified"
            measured = remote(
                "runtime_score",
                {
                    "id": installed["id"],
                    "inputs": {
                        "cases": [{"id": "a", "expected": "yes"}],
                        "results": [{"case_id": "a", "output": "yes"}],
                        "rule": {"kind": "exact"},
                    },
                },
            )
            assert measured["children"][0]["result"]["task_success"] == 1
            assert not api("records", {"kind": "installation"})["items"]
            if with_worker_ml:
                check_training(folder / "data" / "imports", api, remote)
        finally:
            stop_child(server)
    result = {
        "server": "installed and entry points checked",
        "worker": "installed, registered, probed, installed an offline scorer and returned a score",
    }
    if with_worker_ml:
        result["worker_ml"] = (
            "installed server dispatched CPU LoRA training to the installed worker and received a private adapter"
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--with-worker-ml",
        action="store_true",
        help="Also install the worker ML extra and verify a tiny CPU adapter",
    )
    options = parser.parse_args()
    print(
        json.dumps(
            check(options.directory.resolve(), options.offline, options.with_worker_ml),
            indent=2,
        )
    )
