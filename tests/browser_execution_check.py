"""Exercise worker selection and remote review with separate running processes.

The owner and worker use independent temporary workspaces and communicate over
HTTP. Inventory marker records are deliberately small local fixtures. No model
weights, software packages or release metadata are downloaded.
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
from playwright.sync_api import expect, sync_playwright

from lorafactory.runner import stop_child
from lorafactory.store import Store


def runtime_record(name):
    return {
        "name": name,
        "role": "scorer",
        "version": "fixture",
        "status": "verified",
    }


def engine_record(tag, directory):
    return {
        "engine": "llama.cpp",
        "tag": tag,
        "target": "cpu",
        "status": "verified",
        "version": "fixture",
        "directory": str(directory),
    }


def wait_until(predicate, timeout, message):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(0.15)
    raise TimeoutError(message)


def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    origin = f"http://127.0.0.1:{port}"
    identity = "browser-worker"
    token = "temporary-test-token"
    # Build the two stores before the processes start, ensuring the inventory
    # sent by the real worker differs visibly from the owner's inventory.
    with tempfile.TemporaryDirectory(prefix="lorafactory-browser-execution-") as temp:
        root = Path(temp)
        centre, worker = root / "centre", root / "worker"
        centre_store, worker_store = Store(centre), Store(worker)
        centre_store.put("installation", runtime_record("Centre Runtime Marker"))
        centre_store.put("engine_installation", engine_record("b-centre", centre))
        worker_store.put("installation", runtime_record("Worker Runtime Marker"))
        worker_store.put("engine_installation", engine_record("b-worker", worker))
        os_environment = {
            key: value
            for key, value in os.environ.items()
            if key
            in (
                "PATH",
                "SYSTEMROOT",
                "WINDIR",
                "TEMP",
                "TMP",
                "TMPDIR",
                "LANG",
                "VIRTUAL_ENV",
                "UV_CACHE_DIR",
            )
        }
        os_environment["PYTHONUNBUFFERED"] = "1"
        centre_env = {
            **os_environment,
            "LORAFACTORY_WORKERS": json.dumps({identity: token}),
        }
        worker_env = {
            **os_environment,
            "LORAFACTORY_WORKER_TOKEN": token,
        }
        owner = client = None
        with (
            (root / "owner.log").open("w+") as owner_log,
            (root / "worker.log").open("w+") as worker_log,
        ):
            try:
                owner = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "lorafactory.main",
                        "--data-dir",
                        str(centre),
                        "--port",
                        str(port),
                    ],
                    cwd=root,
                    env=centre_env,
                    stdout=owner_log,
                    stderr=subprocess.STDOUT,
                )
                with httpx.Client(base_url=origin, trust_env=False, timeout=5) as web:

                    def ready():
                        if owner.poll() is not None:
                            raise RuntimeError("Temporary owner exited while starting")
                        try:
                            return web.get("/").is_success
                        except httpx.ConnectError:
                            return False

                    wait_until(ready, 30, "Temporary owner did not start")
                    client = subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            "lorafactory.workers",
                            identity,
                            "--url",
                            origin,
                            "--data-dir",
                            str(worker),
                        ],
                        cwd=root,
                        env=worker_env,
                        stdout=worker_log,
                        stderr=subprocess.STDOUT,
                    )

                    def online():
                        if client.poll() is not None:
                            raise RuntimeError("Temporary worker exited while starting")
                        state = web.get("/api/state").raise_for_status().json()
                        return next(
                            (
                                item
                                for item in state["workers"]
                                if item["id"] == identity and item["status"] == "online"
                            ),
                            None,
                        )

                    observed = wait_until(online, 60, "Worker did not check in")
                    assert any(
                        item.get("name") == "Worker Runtime Marker"
                        for item in observed.get("installations", [])
                    ), observed
                    with sync_playwright() as playwright:
                        browser = playwright.chromium.launch(
                            headless=True,
                            executable_path=os.getenv("LORAFACTORY_TEST_CHROMIUM")
                            or None,
                        )
                        page = browser.new_page(viewport={"width": 1280, "height": 900})
                        page.set_default_timeout(60000)
                        errors = []
                        page.on("pageerror", lambda error: errors.append(str(error)))

                        def no_release_network(route):
                            body = route.request.post_data_json
                            if body.get("operation") == "engine_releases":
                                route.fulfill(
                                    status=400,
                                    json={
                                        "detail": "Release discovery disabled in this check"
                                    },
                                )
                            else:
                                route.continue_()

                        page.route("**/api/remote_preview", no_release_network)
                        page.route(
                            "**/api/engine_releases",
                            lambda route: route.fulfill(
                                status=200,
                                json={
                                    "items": [],
                                    "page": 1,
                                    "has_more": False,
                                    "targets": [],
                                    "default_target": "",
                                },
                            ),
                        )
                        page.goto(origin + "/#runtimes")
                        selector = page.get_by_label("Execution worker")
                        expect(selector).to_have_value("local")
                        expect(
                            page.get_by_text("Centre Runtime Marker", exact=True)
                        ).to_be_visible()
                        selector.select_option(identity)
                        expect(
                            page.get_by_text("Worker Runtime Marker", exact=True)
                        ).to_be_visible()
                        expect(
                            page.get_by_text("Centre Runtime Marker", exact=True)
                        ).to_have_count(0)
                        recipe = page.locator(".card").filter(
                            has=page.get_by_role("heading", name="Available recipes")
                        )
                        scorer = recipe.locator(".compact-row").filter(
                            has_text="Deterministic scorer"
                        )
                        with page.expect_response(
                            "**/api/remote_execute", timeout=60000
                        ) as dispatched:
                            scorer.get_by_role("button", name="Review").click()
                        response = dispatched.value
                        if not response.ok:
                            raise RuntimeError(
                                "Remote dispatch failed: " + response.text()
                            )
                        submitted = response.json()
                        expect(recipe.locator(".preview")).to_contain_text(
                            "Deterministic scorer", timeout=90000
                        )

                        def completed():
                            job = (
                                web.post("/api/job", json={"id": submitted["id"]})
                                .raise_for_status()
                                .json()["job"]
                            )
                            if job["status"] in ("failed", "cancelled"):
                                raise RuntimeError(
                                    "Remote runtime review failed: "
                                    + str(job.get("error"))
                                )
                            return job if job["status"] == "succeeded" else None

                        result = wait_until(
                            completed, 30, "Remote review did not complete"
                        )
                        assert result["worker"] == identity
                        assert result["payload"]["operation"] == "runtime_preview"
                        assert (
                            result["result"]["response"]["recipe"]["id"] == "scorer-v1"
                        )
                        page.locator("nav button").filter(has_text="Engines").click()
                        expect(
                            page.get_by_role("heading", name="Engines", exact=True)
                        ).to_be_visible()
                        installed = page.locator(".card").filter(
                            has=page.get_by_role("heading", name="Installed versions")
                        )
                        expect(
                            installed.get_by_text("b-worker", exact=False)
                        ).to_be_visible()
                        expect(
                            installed.get_by_text("b-centre", exact=False)
                        ).to_have_count(0)
                        selector.select_option("local")
                        expect(
                            installed.get_by_text("b-centre", exact=False)
                        ).to_be_visible()
                        expect(
                            installed.get_by_text("b-worker", exact=False)
                        ).to_have_count(0)
                        assert not errors, errors
                        page.unroute_all(behavior="wait")
                        browser.close()
                print(
                    "Real worker selection, worker-specific runtime and engine inventory, and remote runtime review passed."
                )
            except Exception:
                owner_log.flush()
                worker_log.flush()
                owner_log.seek(0)
                worker_log.seek(0)
                print("Owner log tail:", owner_log.read()[-3000:], file=sys.stderr)
                print("Worker log tail:", worker_log.read()[-3000:], file=sys.stderr)
                raise
            finally:
                if client:
                    stop_child(client)
                if owner:
                    stop_child(owner)


if __name__ == "__main__":
    main()
