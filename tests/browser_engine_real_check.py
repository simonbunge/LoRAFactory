"""Check the Engines UI against a real installed engine and local fixture assets.

Run with a disposable workspace containing a verified installation and imported
model/adapter. The application and engine run on two temporary loopback ports.
The script creates and removes only its own server profile.
"""

import argparse
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import httpx
from playwright.sync_api import expect, sync_playwright

from lorafactory.runner import stop_child


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace")
    parser.add_argument("installation_id")
    parser.add_argument("model_id")
    parser.add_argument("--adapter-id")
    parser.add_argument(
        "--template", help="Override the engine's default launch template"
    )
    args = parser.parse_args()
    root = Path(args.workspace).expanduser().resolve(strict=True)
    app_port, engine_port = free_port(), free_port()
    origin = f"http://127.0.0.1:{app_port}"
    name = "Browser integration " + uuid.uuid4().hex[:10]
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "lorafactory.main",
            "--data-dir",
            str(root),
            "--port",
            str(app_port),
        ],
        cwd=root,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(150):
            if proc.poll() is not None:
                raise RuntimeError("Application exited while starting")
            try:
                with urllib.request.urlopen(origin + "/", timeout=0.5):
                    break
            except (urllib.error.URLError, TimeoutError):
                time.sleep(0.1)
        else:
            raise RuntimeError("Application did not start")

        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                headless=True,
                executable_path=os.getenv("LORAFACTORY_TEST_CHROMIUM") or None,
            )
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            page.set_default_timeout(15000)
            errors = []
            page.on("pageerror", lambda error: errors.append(str(error)))
            # Release listing is exercised separately; the real server-management
            # endpoints and all localhost traffic are left untouched here.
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
            page.goto(origin + "/#engines")
            form = page.locator(".engine-config-card form")
            expect(form).to_be_visible()
            form.get_by_label("Server name").fill(name)
            form.get_by_label("Engine installation").select_option(args.installation_id)
            form.get_by_label("Model", exact=True).select_option(args.model_id)
            if args.adapter_id:
                form.get_by_label("Adapter", exact=True).select_option(args.adapter_id)
            form.get_by_label("Port", exact=True).fill(str(engine_port))
            template = form.get_by_label("Launch command template")
            if args.template:
                template.fill(args.template)
            with page.expect_response("**/api/engine_preview", timeout=300000) as reply:
                form.get_by_role("button", name="Preview server").click()
            preview = reply.value
            if not preview.ok:
                raise RuntimeError("Preview failed: " + preview.text())
            plan = preview.json()["plan"]
            assert plan["installation_id"] == args.installation_id
            assert plan["model_id"] == args.model_id
            assert plan["adapter_id"] == args.adapter_id
            assert plan["port"] == engine_port and plan["host"] == "127.0.0.1"
            expect(page.get_by_text("Launch preview")).to_be_visible()
            with page.expect_response("**/api/engine_start", timeout=300000) as reply:
                page.get_by_role("button", name="Save and start").click()
            if not reply.value.ok:
                raise RuntimeError("Start failed: " + reply.value.text())

            deadline = time.monotonic() + 610
            server = page.locator(".engine-server").filter(has_text=name)
            expect(server).to_be_visible()
            while not server.get_by_text("running", exact=True).count():
                if server.get_by_text("failed", exact=True).count():
                    server.get_by_role("button", name="Logs").click()
                    raise RuntimeError("Engine failed: " + server.inner_text())
                if time.monotonic() >= deadline:
                    raise TimeoutError("Engine did not become ready")
                page.locator(".topbar button").click()
                time.sleep(0.5)

            with httpx.Client(trust_env=False, timeout=10) as client:
                models = client.get(f"http://127.0.0.1:{engine_port}/v1/models")
                models.raise_for_status()
                model_ids = [row["id"] for row in models.json()["data"]]
                assert "lf-base" in model_ids
            screenshot_dir = os.getenv("LORAFACTORY_SCREENSHOTS")
            if screenshot_dir:
                Path(screenshot_dir).mkdir(parents=True, exist_ok=True)
                page.screenshot(
                    path=str(Path(screenshot_dir) / "engines-live.png"), full_page=True
                )
            server.get_by_role("button", name="Logs").click()
            expect(server.get_by_text("Server log")).to_be_visible()
            page.locator("nav button").filter(has_text="Experiments").click()
            selector = (
                page.locator("form")
                .filter(has_text="Preview combinations")
                .get_by_label("Engine")
            )
            option = selector.get_by_role("option", name=name, exact=False)
            expect(option).to_be_attached()
            assert option.get_attribute("value").startswith("server:")
            page.locator("nav button").filter(has_text="Engines").click()
            server = page.locator(".engine-server").filter(has_text=name)
            with page.expect_response("**/api/engine_stop") as reply:
                server.get_by_role("button", name="Stop", exact=True).click()
            assert reply.value.ok, reply.value.text()
            expect(server.get_by_text("stopped", exact=True)).to_be_visible()
            page.once("dialog", lambda dialog: dialog.accept())
            with page.expect_response("**/api/engine_delete") as reply:
                server.get_by_role("button", name="Remove", exact=True).click()
            assert reply.value.ok, reply.value.text()
            expect(page.locator(".engine-server").filter(has_text=name)).to_have_count(
                0
            )
            assert not errors, errors
            browser.close()
        print(
            "Real engine UI preview, model and adapter binding, startup, health, logs, benchmark selection and shutdown passed."
        )
    finally:
        stop_child(proc)


if __name__ == "__main__":
    main()
