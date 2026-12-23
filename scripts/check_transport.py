"""Run against a disposable installed package with real HTTP, stdio and client disconnect."""

import json
import os
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx

from lorafactory.runner import stop_child


def entry_point(name):
    command = shutil.which(name, path=str(Path(sys.executable).parent))
    if not command:
        raise RuntimeError(f"Missing installed entry point {name} in this environment")
    return command


with socket.socket() as sock:
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
with tempfile.TemporaryDirectory() as tmp:
    token = secrets.token_urlsafe()
    env = dict(
        os.environ, LORAFACTORY_MCP_TOKEN=token, LORAFACTORY_MCP_SCOPES="read,run"
    )
    app = subprocess.Popen(
        [entry_point("lorafactory"), "--port", str(port), "--data-dir", tmp],
        env=env,
        cwd=tmp,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False) as web:
            for _ in range(100):
                try:
                    web.get("/").raise_for_status()
                    break
                except httpx.ConnectError:
                    time.sleep(0.1)
            packet = {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "worker_probe",
                    "arguments": {
                        "params": {"worker_id": "local"},
                        "request_key": "launch",
                    },
                },
            }
            call = subprocess.run(
                [entry_point("lorafactory-mcp"), "--port", str(port)],
                input=json.dumps(packet) + "\n",
                text=True,
                capture_output=True,
                check=True,
                env=env,
                cwd=tmp,
                timeout=30,
            )
            uid = json.loads(call.stdout)["result"]["structuredContent"]["id"]
            for _ in range(100):
                jobs = web.get("/api/state").json()["jobs"]
                if len(jobs) == 1 and jobs[0]["status"] == "succeeded":
                    break
                time.sleep(0.1)
            assert (
                len(jobs) == 1
                and jobs[0]["id"] == uid
                and jobs[0]["status"] == "succeeded"
            ), jobs
            print(
                "Authenticated stdio bridge completed a durable worker probe visible over live HTTP."
            )
    finally:
        stop_child(app)
