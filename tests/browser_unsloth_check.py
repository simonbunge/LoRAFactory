"""Submit a real one-step job in a disposable check_unsloth.py workspace.

Run with an installed wheel and a headless Chromium. Never point this at a
user workspace. No routes are mocked. All browser requests stay on loopback.
"""

import json
import os
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
from playwright.sync_api import sync_playwright

from lorafactory.store import Store


def run(scratch):
    root = Path(scratch).resolve()
    previous = json.loads((root / "unsloth-evidence.json").read_text())
    store = Store(root / "data")
    source_job = store.job(previous["direct_sft"]["none"]["job_id"])
    original = source_job["payload"]["plan"]
    assert previous["fixture"].startswith("random tiny local Llama")
    assert not any(
        j["status"] in ("queued", "running", "blocked") for j in store.jobs()
    )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    token = secrets.token_urlsafe()
    origin = f"http://127.0.0.1:{port}"
    app = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "lorafactory.main",
            "--port",
            str(port),
            "--data-dir",
            str(store.root),
        ],
        cwd=root,
        env={
            **os.environ,
            "LORAFACTORY_MCP_TOKEN": token,
            "LORAFACTORY_MCP_SCOPES": "read",
        },
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        with (
            httpx.Client(base_url=origin, trust_env=False, timeout=60) as http,
            sync_playwright() as pw,
        ):
            for _ in range(150):
                if app.poll() is not None:
                    raise RuntimeError("Local test service failed to start")
                try:
                    http.get("/").raise_for_status()
                    break
                except httpx.ConnectError:
                    time.sleep(0.1)
            browser = pw.chromium.launch(
                headless=True,
                executable_path=os.getenv("LORAFACTORY_TEST_CHROMIUM") or None,
            )
            page = browser.new_page()
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))

            def local(route):
                if route.request.url.startswith(origin + "/"):
                    route.continue_()
                else:
                    errors.append(route.request.url)
                    route.abort()

            page.route("**/*", local)
            page.goto(origin)
            page.locator("nav button").filter(has_text="Factory").click()
            form = page.locator("form").filter(has_text="Preview jobs")
            form.get_by_label("Target models").select_option(
                original["rows"][0]["target_id"]
            )
            form.get_by_label("Training mix").select_option(original["mix_id"])
            form.get_by_label("Trainer installation").select_option(
                previous["runtime_installation"]
            )
            form.get_by_label("Training steps").fill("1")
            form.get_by_label("Checkpoint interval").fill("1")
            form.get_by_label("Maximum length").fill("64")
            with page.expect_response(origin + "/api/factory_preview") as reply:
                form.get_by_role("button", name="Preview jobs").click()
            resp = reply.value
            assert resp.ok, resp.text()
            plan = resp.json()["plan"]
            assert (
                plan["rows"][0]["eligible"] and plan["preset"]["trainer"] == "unsloth"
            )
            assert plan["preset"]["steps"] == 1 and plan["preset"]["device"] == "mlx"
            rpc = http.post(
                "/mcp",
                headers={
                    "Authorization": "Bearer " + token,
                    "Accept": "application/json, text/event-stream",
                },
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "factory_preview",
                        "arguments": {"params": resp.request.post_data_json},
                    },
                },
            )
            assert rpc.json()["result"]["structuredContent"]["plan"] == plan
            with page.expect_response(origin + "/api/factory_launch") as launched:
                page.get_by_role("button", name="Launch eligible jobs").click()
            assert launched.value.ok, launched.value.text()
            (job,) = launched.value.json()["jobs"]
            assert job["payload"]["plan"]["digest"] == plan["digest"]
            browser.close()
            for _ in range(360):
                job = store.job(job["id"])
                if job["status"] in ("succeeded", "failed", "cancelled", "lost"):
                    break
                time.sleep(1)
            assert job["status"] == "succeeded", job["message"]
            training = job["result"]["training"]
            assert training["backend"] == "unsloth-mlx"
            assert training["load_check"]["native_checkpoint_match"] and not errors, (
                errors
            )
            print(
                json.dumps(
                    dict(
                        browser="Chromium",
                        mcp_plan_match=True,
                        digest=plan["digest"],
                        job=job["id"],
                        status=job["status"],
                        backend=training["backend"],
                        step=training["selected_step"],
                        native_checkpoint_match=True,
                        logit_max_abs_delta=training["load_check"][
                            "logit_max_abs_delta"
                        ],
                    )
                )
            )
    finally:
        app.terminate()
        app.wait(timeout=20)


if __name__ == "__main__":
    run(sys.argv[1])
