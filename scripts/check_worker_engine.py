"""Separate server and worker processes, reviewed staging, real paired inference.

Uses a disposable worker workspace with an existing verified engine installation.
The supplied fixture must be a trusted, compatible base and adapter pair.
"""

import argparse
import json
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

if __package__:
    from ._fixture_approvals import review_fixture_outputs
else:
    from _fixture_approvals import review_fixture_outputs

from lorafactory.catalog import Catalog
from lorafactory.runner import stop_child
from lorafactory.store import Store


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def wait(read, timeout=90):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            answer = read()
            if answer:
                return answer
        except httpx.ConnectError:
            pass
        time.sleep(0.25)
    raise TimeoutError("Timed out waiting for the worker or server")


def run(args, root):
    worker_dir = Path(args.worker_dir).resolve(strict=True)
    if (
        not (worker_dir / "factory.sqlite3").is_file()
        or (worker_dir / "worker-credential.json").exists()
    ):
        raise ValueError(
            "Choose a disposable test workspace without an existing worker credential"
        )
    worker = Store(worker_dir)
    installation = worker.get(args.installation_id, "engine_installation")
    if (
        installation["status"] != "verified"
        or worker.list("engine_server")
        or any(
            j["status"] in ("queued", "blocked", "running", "paused")
            for j in worker.jobs()
        )
    ):
        raise ValueError(
            "Select an idle disposable worker with no server profiles and a verified installation"
        )
    centre = Store(root)
    catalog = Catalog(centre)
    model = catalog.import_local(str(Path(args.model).resolve(strict=True)), "model")
    adapter = catalog.import_local(
        str(Path(args.adapter).resolve(strict=True)), "adapter"
    )
    centre.call("catalog_bind_base", {"id": adapter["id"], "base_id": model["id"]})
    ui, api, port = free_port(), free_port(), free_port()
    if len({ui, api, port}) != 3:
        raise ValueError("Port collision. Retry the check.")
    token = secrets.token_urlsafe(32)
    url = f"http://127.0.0.1:{api}"
    owner = subprocess.Popen(
        [
            args.server_python,
            "-m",
            "lorafactory.main",
            "--data-dir",
            str(root),
            "--port",
            str(ui),
            "--worker-port",
            str(api),
        ],
        env=dict(os.environ, LORAFACTORY_WORKERS=json.dumps({"node": token})),
        stdout=subprocess.DEVNULL,
    )
    client = None
    try:
        with httpx.Client(
            base_url=f"http://127.0.0.1:{ui}", trust_env=False, timeout=30
        ) as web:
            wait(lambda: web.get("/").is_success)
            assert httpx.get(url + "/api/state", trust_env=False).status_code == 404
            client = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "lorafactory.workers",
                    "node",
                    "--url",
                    url,
                    "--data-dir",
                    str(worker_dir),
                ],
                env=dict(os.environ, LORAFACTORY_WORKER_TOKEN=token),
            )

            def call(action, **params):
                r = web.post("/api/" + action, json=params)
                if not r.is_success:
                    raise ValueError(f"{action} failed with {r.text[:600]}")
                return r.json()

            def inventory():
                return call("remote_inventory", worker_id="node").get("engines", {})

            def execute(op, **params):
                data = dict(worker_id="node", operation=op, params=params)
                review = call("remote_preview", **data)
                assert review["eligible"], review["reasons"]
                job = call("remote_execute", **data, digest=review["digest"])

                def done():
                    current = call("job", id=job["id"])["job"]
                    if current["status"] == "succeeded":
                        if op == "benchmark_launch":
                            review_fixture_outputs(
                                lambda action, params: call(action, **params),
                                [job["id"]],
                                "benchmark",
                                2,
                                [
                                    child["trial_id"]
                                    for child in current["result"]["children"]
                                    if child["action"] == "benchmark_trial"
                                ],
                            )
                        return (current["result"]["response"],)
                    if current["status"] != "running" and current["status"] != "queued":
                        raise RuntimeError(
                            op
                            + " failed. "
                            + str(current.get("error") or current["message"])
                        )

                return wait(done, args.timeout)[0]

            wait(lambda: inventory().get("installations"))
            profile = dict(
                name="Remote inference check",
                installation_id=args.installation_id,
                model_id=model["id"],
                adapter_id=adapter["id"],
                port=port,
            )
            if args.template:
                profile["template"] = args.template
            plan = execute("engine_preview", **profile)
            server = execute("engine_save", **profile, digest=plan["digest"])
            uid = server["id"]
            try:
                execute("engine_start", id=uid, digest=server["plan_digest"])

                def running():
                    instance = next(s for s in inventory()["servers"] if s["id"] == uid)
                    if instance["status"] == "failed":
                        raise RuntimeError(instance.get("error"))
                    return instance["status"] == "running"

                wait(running, args.timeout)
                engine = "server:" + uid
                execute(
                    "benchmark_probe",
                    base_id=model["id"],
                    adapter_id=adapter["id"],
                    engine_id=engine,
                )
                workload = call(
                    "benchmark_workload_create",
                    name="Remote inference",
                    cases=[
                        dict(id="one", prompt="hello", expected="yes", max_new_tokens=3)
                    ],
                )
                spec = dict(
                    bases=[model["id"]],
                    adapters=[adapter["id"]],
                    workloads=[workload["id"]],
                    engines=[engine],
                )
                preview = execute("benchmark_preview", **spec)
                assert preview["counts"]["matched_pairs"] == 1, preview["cells"]
                experiment = execute(
                    "benchmark_freeze",
                    **spec,
                    expected_manifest_hash=preview["manifest_hash"],
                )
                execute("benchmark_launch", id=experiment["id"])
                report = call("benchmark_comparison", id=experiment["id"])
                assert report["comparison"]["count"] == 1 and len(report["facts"]) == 2
                trials = centre.list("benchmark_result")
                assert len(trials) == 2 and all(
                    t["results"][0]["status"] == "succeeded"
                    and t["remote_worker"] == "node"
                    for t in trials
                )
                return dict(
                    engine=installation["engine"],
                    target=installation["target"],
                    tag=installation["tag"],
                    trials=2,
                    matched_pairs=1,
                    tokens=[t["results"][0]["output_tokens"] for t in trials],
                    worker_jobs=len(centre.jobs()),
                )
            finally:
                execute("engine_stop", id=uid)
                execute("engine_delete", id=uid)
    finally:
        if client:
            stop_child(client)
        stop_child(owner)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("worker_dir", "installation_id", "model", "adapter"):
        parser.add_argument(name)
    parser.add_argument("--server-python", default=sys.executable)
    parser.add_argument("--template")
    parser.add_argument("--timeout", type=int, default=300)
    with tempfile.TemporaryDirectory() as root:
        print(json.dumps(run(parser.parse_args(), Path(root)), indent=2))
