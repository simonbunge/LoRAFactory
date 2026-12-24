"""Exercise the Engines screen with controlled service responses.

The browser, application and loopback server are real. Installation and engine
process actions are simulated here; dedicated backend tests exercise those paths.
"""

import os
import re
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

from lorafactory.engine_commands import DEFAULTS
from lorafactory.runner import stop_child


def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    origin = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory(prefix="lorafactory-browser-engines-") as root:
        proc = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "lorafactory.main",
                "--data-dir",
                root,
                "--port",
                str(port),
            ],
            cwd=root,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            for _ in range(100):
                if proc.poll() is not None:
                    raise RuntimeError("Application did not start")
                try:
                    with urllib.request.urlopen(origin + "/", timeout=0.5):
                        break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(0.1)
            else:
                raise RuntimeError("Application did not respond")

            installs = []
            servers = []
            pin_jobs = []
            requests = []
            defaults = DEFAULTS
            assets = [
                {
                    "id": "model-1",
                    "name": "Fixture model",
                    "kind": "model",
                    "replica": {"status": "verified"},
                },
                {
                    "id": "adapter-1",
                    "name": "Fixture adapter",
                    "kind": "adapter",
                    "replica": {"status": "verified"},
                },
            ]

            def api(route):
                name = route.request.url.split("/")[-1]
                payload = route.request.post_data_json or {}
                requests.append((name, payload))
                if name == "engine_list":
                    body = {
                        "root": str(Path(root) / "engines"),
                        "installations": installs,
                        "servers": servers,
                        "defaults": defaults,
                    }
                elif name == "engine_releases":
                    page = payload.get("page", 1)
                    body = {
                        "items": [
                            {
                                "tag": (
                                    "v0.14.1"
                                    if payload["engine"] == "vllm"
                                    else "b4000"
                                )
                                if page == 1
                                else "b3999",
                                "name": "Fixture",
                                "url": "https://github.com/example",
                                "prerelease": False,
                            }
                        ],
                        "page": page,
                        "has_more": page == 1,
                        "targets": [
                            {
                                "id": "cpu",
                                "label": "CPU",
                                "supported": True,
                                "reason": None,
                            },
                            {
                                "id": "unavailable",
                                "label": "Unavailable device",
                                "supported": False,
                                "reason": "Missing accelerator",
                            },
                        ],
                        "default_target": "cpu",
                    }
                elif name == "engine_install_preview":
                    body = {
                        "plan": {
                            **payload,
                            "supported": payload["target"] == "cpu",
                            "reason": None
                            if payload["target"] == "cpu"
                            else "Missing accelerator",
                            "directory": str(Path(root) / "engines" / "fixture"),
                            "source_url": "https://github.com/example/release",
                            "commands": ["download exact release"],
                            "prerequisites": ["network"],
                            "isolation": "Separate directory",
                        },
                        "digest": "install-digest",
                    }
                    if payload["tag"] == "b3998" and not pin_jobs:
                        body["plan"].update(
                            supported=False,
                            needs_checksums=True,
                            reason="No SHA-256 digest",
                        )
                elif name == "engine_pin_release":
                    assert (
                        payload["tag"] == "b3998"
                        and payload["digest"] == "install-digest"
                    )
                    body = {"id": "pin-1", "status": "succeeded"}
                    pin_jobs.append(body)
                elif name == "state" and pin_jobs:
                    response = route.fetch()
                    body = response.json()
                    body["jobs"] += pin_jobs
                elif name == "engine_install":
                    installs.append(
                        {
                            "id": "install-1",
                            "engine": payload["engine"],
                            "tag": payload["tag"],
                            "target": payload["target"],
                            "status": "verified",
                            "directory": str(Path(root) / "engines" / "fixture"),
                            "executable": "fixture",
                            "version": "b3999",
                            "log": "Version checked",
                        }
                    )
                    body = {"id": "job-1"}
                elif name == "engine_preview":
                    body = {
                        "plan": {
                            "endpoint": f"http://127.0.0.1:{payload['port']}",
                            "directory": str(Path(root) / "engines"),
                            "variables": {
                                "MODEL": "/fixture/model.gguf",
                                "ADAPTER": "/fixture/adapter.gguf",
                            },
                            "command": "fixture --model /fixture/model.gguf --port "
                            + str(payload["port"]),
                        },
                        "digest": "server-digest",
                    }
                elif name == "engine_save":
                    server = {
                        "id": "server-1",
                        **payload,
                        "engine": "llama.cpp",
                        "tag": "b3999",
                        "status": "stopped",
                        "endpoint": f"http://127.0.0.1:{payload['port']}",
                        "plan_digest": "server-digest",
                    }
                    servers[:] = [server]
                    body = server
                elif name in ("engine_start", "engine_restart"):
                    servers[0]["status"] = "running"
                    body = servers[0]
                elif name == "engine_stop":
                    servers[0]["status"] = "stopped"
                    body = servers[0]
                elif name == "engine_logs":
                    body = {
                        "text": "Fixture server is ready",
                        "status": servers[0]["status"],
                    }
                elif name == "engine_delete":
                    servers.clear()
                    body = {"id": payload["id"]}
                elif name == "engine_uninstall_preview":
                    body = {
                        "digest": "remove-digest",
                        "directory": str(Path(root) / "engines" / "fixture"),
                        "server_ids": [],
                        "blocked": False,
                        "reason": None,
                    }
                elif name == "engine_uninstall":
                    installs.clear()
                    body = {"id": payload["id"]}
                elif name == "catalog_list":
                    body = {"assets": assets}
                else:
                    route.continue_()
                    return
                route.fulfill(status=200, json=body)

            with sync_playwright() as pw:
                browser = pw.chromium.launch(
                    headless=True,
                    executable_path=os.getenv("LORAFACTORY_TEST_CHROMIUM") or None,
                )
                page = browser.new_page(viewport={"width": 1440, "height": 1000})
                page.set_default_timeout(8000)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.route("**/api/**", api)
                page.goto(origin + "/#engines")
                expect(
                    page.get_by_role("heading", name="Engines", exact=True)
                ).to_be_visible()
                expect(
                    page.get_by_role("combobox", name=re.compile(r"^GitHub release"))
                ).to_be_visible()
                page.locator(".engine-install-card").get_by_role(
                    "combobox"
                ).first.select_option("vllm")
                expect(
                    page.get_by_role("combobox", name=re.compile(r"^GitHub release"))
                ).to_have_value("")
                page.get_by_role(
                    "combobox", name=re.compile(r"^GitHub release")
                ).select_option("v0.14.1")
                expect(page.get_by_label("Exact release tag")).to_have_value("v0.14.1")
                page.locator(".engine-install-card").get_by_role(
                    "combobox"
                ).first.select_option("llama.cpp")
                page.get_by_role("button", name="Load older releases").click()
                page.get_by_role(
                    "combobox", name=re.compile(r"^GitHub release")
                ).select_option("b3999")
                expect(page.get_by_label("Exact release tag")).to_have_value("b3999")
                page.get_by_label("Installation target").select_option("unavailable")
                expect(page.get_by_text("Missing accelerator")).to_be_visible()
                page.get_by_label("Installation target").select_option("cpu")
                page.get_by_role("button", name="Review installation").click()
                expect(page.get_by_text("Installation review")).to_be_visible()
                page.get_by_label("Exact release tag").fill("b3998")
                expect(page.get_by_text("Installation review")).to_have_count(0)
                page.get_by_role("button", name="Review installation").click()
                expect(
                    page.get_by_role("button", name="Install reviewed version")
                ).to_have_count(0)
                page.get_by_role("button", name="Calculate checksums").click()
                expect(
                    page.get_by_text("Checksums calculated.", exact=False)
                ).to_be_visible()
                expect(
                    page.get_by_role("button", name="Install reviewed version")
                ).to_be_enabled()
                assert not installs
                page.get_by_label("Exact release tag").fill("b3999")
                page.get_by_role("button", name="Review installation").click()
                page.get_by_role("button", name="Install reviewed version").click()
                expect(
                    page.get_by_text("No verified engine installations yet")
                ).to_have_count(0)
                form = page.locator(".engine-config-card form")
                form.get_by_label("Server name").fill("Fixture server")
                form.get_by_label("Engine installation").select_option("install-1")
                form.get_by_label("Model", exact=True).select_option("model-1")
                form.get_by_label("Adapter", exact=True).select_option("adapter-1")
                expect(form.get_by_label("Launch command template")).to_have_value(
                    DEFAULTS["llama.cpp"]["adapter_template"]
                )
                form.get_by_label("Port", exact=True).fill("9187")
                form.get_by_role("button", name="Preview server").click()
                expect(page.get_by_text("Launch preview")).to_be_visible()
                form.get_by_label("Port", exact=True).fill("9188")
                expect(page.get_by_text("Launch preview")).to_have_count(0)
                form.get_by_label("Port", exact=True).fill("9187")
                form.get_by_role("button", name="Preview server").click()
                expect(page.get_by_text("Launch preview")).to_be_visible()
                expect(
                    page.get_by_text("http://127.0.0.1:9187", exact=True).first
                ).to_be_visible()
                screenshot_dir = os.getenv("LORAFACTORY_SCREENSHOTS")
                if screenshot_dir:
                    Path(screenshot_dir).mkdir(parents=True, exist_ok=True)
                    page.screenshot(
                        path=str(Path(screenshot_dir) / "engines-desktop.png"),
                        full_page=True,
                    )
                page.set_viewport_size({"width": 768, "height": 820})
                expect(
                    page.get_by_role("heading", name="Engines", exact=True)
                ).to_be_visible()
                assert page.evaluate(
                    "document.documentElement.scrollWidth <= window.innerWidth"
                )
                if screenshot_dir:
                    page.screenshot(
                        path=str(Path(screenshot_dir) / "engines-laptop.png"),
                        full_page=True,
                    )
                page.set_viewport_size({"width": 1440, "height": 1000})
                page.get_by_role("button", name="Save and start").click()
                expect(
                    page.locator(".engine-server")
                    .filter(has_text="Fixture server")
                    .get_by_text("running", exact=True)
                ).to_be_visible()
                expect(page.get_by_text("Fixture server is ready")).to_be_visible()
                assert (
                    "engine_start",
                    {"id": "server-1", "digest": "server-digest"},
                ) in requests
                page.get_by_role("button", name="Server instances · 1").click()
                server = page.locator(".engine-server").filter(
                    has_text="Fixture server"
                )
                with page.expect_response("**/api/engine_restart"):
                    server.get_by_role("button", name="Restart", exact=True).click()
                assert (
                    "engine_restart",
                    {"id": "server-1", "digest": "server-digest"},
                ) in requests
                page.locator("nav button").filter(has_text="Experiments").click()
                selector = (
                    page.locator("form")
                    .filter(has_text="Preview combinations")
                    .get_by_label("Engine")
                )
                selector.select_option("server:server-1")
                assert selector.input_value() == "server:server-1"
                page.locator("nav button").filter(has_text="Library").click()
                page.get_by_role("row").filter(has_text="Fixture adapter").click()
                probe = page.get_by_label("Probe engine")
                probe.select_option("server:server-1")
                assert probe.input_value() == "server:server-1"
                page.get_by_role("button", name="Close").first.click()
                page.locator("nav button").filter(has_text="Engines").click()
                server = page.locator(".engine-server").filter(
                    has_text="Fixture server"
                )
                server.get_by_role("button", name="Stop", exact=True).click()
                expect(server.get_by_text("stopped", exact=True)).to_be_visible()
                page.once("dialog", lambda dialog: dialog.accept())
                server.get_by_role("button", name="Remove", exact=True).click()
                expect(page.get_by_text("No servers configured")).to_be_visible()
                page.get_by_role("button", name="Uninstall…").click()
                expect(page.get_by_text("Remove this installation?")).to_be_visible()
                page.get_by_role("button", name="Remove installation").click()
                expect(page.get_by_text("No engine versions installed")).to_be_visible()
                assert not errors, errors
                browser.close()
            print(
                "Engine navigation, version review, server preview and lifecycle, logs and benchmark selectors passed with simulated services."
            )
        finally:
            stop_child(proc)


if __name__ == "__main__":
    main()
