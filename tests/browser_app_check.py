"""Check real app navigation offline in a disposable headless browser.

Run separately with `.venv/bin/python tests/browser_app_check.py`. The optional
LORAFACTORY_TEST_CHROMIUM variable selects an existing Chromium executable.
"""

import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright


def main():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    origin = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory(prefix="lorafactory-browser-app-") as root:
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
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            cwd=root,
        )
        try:
            for _ in range(100):
                if proc.poll() is not None:
                    raise RuntimeError(f"Test server exited with {proc.returncode}")
                try:
                    with urllib.request.urlopen(origin + "/", timeout=0.5):
                        break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(0.1)
            else:
                raise RuntimeError("Test server failed to start")
            with sync_playwright() as p:
                browser = p.chromium.launch(
                    headless=True,
                    executable_path=os.getenv("LORAFACTORY_TEST_CHROMIUM") or None,
                )
                page = browser.new_page()
                errors, blocked = [], []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.on(
                    "response",
                    lambda response: (
                        errors.append(f"{response.status} {response.url}")
                        if response.status >= 400
                        else None
                    ),
                )

                def guard(route):
                    if route.request.url.startswith(origin + "/"):
                        route.continue_()
                    else:
                        blocked.append(route.request.url)
                        route.abort()

                page.route("**/*", guard)
                page.goto(origin + "/")
                page.locator("h1").wait_for()
                assert page.locator("h1").inner_text() == "Overview"
                screenshot_dir = os.getenv("LORAFACTORY_SCREENSHOTS")
                if screenshot_dir:
                    Path(screenshot_dir).mkdir(parents=True, exist_ok=True)
                    page.screenshot(
                        path=str(Path(screenshot_dir) / "overview.png"), full_page=True
                    )
                for label in [
                    "Discover",
                    "Library",
                    "Jobs",
                    "Settings",
                    "Runtimes",
                    "Factory",
                    "Workloads",
                    "Experiments",
                    "Results",
                    "Publish",
                ]:
                    page.locator("nav button").filter(has_text=label).click()
                    assert page.locator("h1").inner_text() == label
                    if label == "Factory":
                        factory_form = page.locator("form").filter(
                            has_text="Preview jobs"
                        )
                        method = factory_form.locator("select").first
                        assert method.input_value() == "direct_sft"
                        assert (
                            factory_form.locator("label")
                            .filter(has_text="Training mix")
                            .is_visible()
                        )
                        assert (
                            factory_form.locator("label")
                            .filter(has_text="Source base")
                            .count()
                            == 0
                        )
                        method.select_option("cross_lora")
                        assert (
                            factory_form.locator("label")
                            .filter(has_text="Source base")
                            .is_visible()
                        )
                        assert (
                            factory_form.locator("label")
                            .filter(has_text="Training mix")
                            .count()
                            == 0
                        )
                        method.select_option("trans_lora")
                        assert (
                            factory_form.locator("label")
                            .filter(has_text="Verified transfer kit")
                            .is_visible()
                        )
                        assert (
                            factory_form.locator("label")
                            .filter(has_text="Source base")
                            .count()
                            == 0
                        )
                        if screenshot_dir:
                            page.screenshot(
                                path=str(Path(screenshot_dir) / "factory.png"),
                                full_page=True,
                            )
                assert not errors, errors
                assert not blocked, blocked
                browser.close()
            print(
                "Offline application navigation passed without browser errors or external requests"
            )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


if __name__ == "__main__":
    main()
