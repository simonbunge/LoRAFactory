"""Submit a real one-step job in a disposable check_unsloth.py workspace.

Run with an installed wheel and a headless Chromium. Never point this at a
user workspace. No routes are mocked. All browser requests stay on loopback.
"""

import argparse
import json
import os
import re
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
from playwright.sync_api import sync_playwright

from lorafactory.catalog import Catalog
from lorafactory.runner import stop_child
from lorafactory.store import Store
from lorafactory.unsloth_fixture import check_training


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_context(store, previous, expected_device=None):
    """Validate the recorded fixture before opening a browser or starting a server."""
    require(
        previous.get("status", "succeeded") == "succeeded"
        and previous.get("fixture", "").startswith("random tiny local Llama"),
        "Expected a successful synthetic Unsloth fixture",
    )
    summary = previous["direct_sft"]["none"]
    source_job = store.job(summary["job_id"])
    require(
        source_job["status"] == "succeeded" and source_job["action"] == "factory_train",
        "Source training job did not succeed",
    )
    original = source_job["payload"]["plan"]
    preset = original["preset"]
    device = preset.get("device")
    installation_id = preset.get("installation_id")
    require(
        preset.get("trainer") == "unsloth"
        and isinstance(device, str)
        and bool(device)
        and bool(installation_id),
        "Source plan has no Unsloth device or installation",
    )
    backend = f"unsloth-{device}"
    require(
        (expected_device in (None, "auto", device))
        and previous.get("device", device) == device
        and previous.get("backend", backend) == backend
        and previous.get("runtime_installation") == installation_id
        and previous.get("probe", {}).get("device") == device,
        "Evidence does not match the source device or installation",
    )
    installation = store.get(installation_id, "installation")
    recipe = installation.get("recipe", {})
    require(
        installation.get("status") == "verified"
        and installation.get("role") == "trainer"
        and recipe.get("device") == device
        and recipe.get("id") == backend
        and installation.get("probes")
        and installation["probes"][-1]["result"].get("device") == device,
        "Source trainer installation is not verified for this device",
    )
    runtime = original.get("trainer_runtime") or {}
    require(
        runtime.get("id") == installation_id and runtime.get("device") == device,
        "Frozen trainer runtime does not match the source plan",
    )
    result = source_job.get("result") or {}
    training = result.get("training") or {}
    check_training(training, device, installation_id)
    evidence_training = summary.get("training") or {}
    require(
        evidence_training.get("backend") == backend
        and evidence_training.get("trainer_installation_id") == installation_id
        and evidence_training.get("selected_step") == training.get("selected_step")
        and summary.get("adapter_id") == (result.get("asset") or {}).get("id")
        and summary.get("plan_digest") == original.get("digest"),
        "Recorded evidence does not match the source job",
    )
    require(
        not any(j["status"] in ("queued", "running", "blocked") for j in store.jobs()),
        "The fixture workspace has unfinished jobs",
    )
    return original, device, installation_id


def run(scratch, expected_device=None):
    # Keep the installed application on the import path when checking a wheel.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from _fixture_approvals import review_store_outputs

    root = Path(scratch).resolve()
    previous = json.loads((root / "unsloth-evidence.json").read_text())
    store = Store(root / "data")
    original, device, installation_id = source_context(store, previous, expected_device)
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
            form.locator("select").filter(
                has=page.locator('option[value="unsloth"]')
            ).select_option("unsloth")
            form.get_by_label(re.compile(r"^Training device")).select_option(device)
            form.get_by_label("Trainer installation").select_option(installation_id)
            form.get_by_label("Base quantization").select_option("none")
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
            assert (
                plan["preset"]["steps"] == 1
                and plan["preset"]["device"] == device
                and plan["preset"]["installation_id"] == installation_id
                and plan["trainer_runtime"]["id"] == installation_id
                and plan["trainer_runtime"]["device"] == device
            )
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
            check_training(training, device, installation_id)
            assert training["steps"] == 1 and training["selected_step"] == 1
            review_store_outputs(store, [job["id"]], "adapter", 1)
            asset = Catalog(store).verify(job["result"]["asset"]["id"])
            assert (
                asset["kind"] == "adapter" and asset["replica"]["status"] == "verified"
            )
            assert asset["metadata"]["training_device"] == device
            assert asset["metadata"]["trainer_installation_id"] == installation_id
            assert not errors, errors
            print(
                json.dumps(
                    {
                        "browser": "Chromium",
                        "mcp_plan_match": True,
                        "digest": plan["digest"],
                        "job": job["id"],
                        "status": job["status"],
                        "backend": training["backend"],
                        "device": device,
                        "step": training["selected_step"],
                        "native_checkpoint_match": True,
                        "logit_max_abs_delta": training["load_check"][
                            "logit_max_abs_delta"
                        ],
                    }
                )
            )
    finally:
        stop_child(app, timeout=20)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scratch", help="Disposable workspace used by check_unsloth.py")
    parser.add_argument(
        "--device", default="auto", help="Use the source device or require a match"
    )
    args = parser.parse_args()
    run(args.scratch, args.device)
