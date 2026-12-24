"""Exercise workload curation through the packaged UI and real service.

This uses a disposable workspace and local Chromium with synthetic cases.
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


def main():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    origin = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory(prefix="lorafactory-workloads-") as root:
        process = subprocess.Popen(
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
            with httpx.Client(trust_env=False) as client:
                for _ in range(120):
                    if process.poll() is not None:
                        raise RuntimeError("Application exited while starting")
                    try:
                        client.get(origin).raise_for_status()
                        break
                    except httpx.ConnectError:
                        time.sleep(0.1)
                else:
                    raise RuntimeError("Application did not start")
            with sync_playwright() as browser_api:
                browser = browser_api.chromium.launch(
                    headless=True,
                    executable_path=os.getenv("LORAFACTORY_TEST_CHROMIUM") or None,
                )
                page = browser.new_page(viewport={"width": 1440, "height": 1000})
                page.set_default_timeout(15000)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.goto(origin + "/#workloads")
                expect(
                    page.get_by_role("heading", name="Workloads", exact=True)
                ).to_be_visible()
                editor = page.locator("#workload-editor")
                editor.get_by_label("Workload name").fill("Support questions")
                editor.get_by_label("Workload tags").fill("support, held-out")
                editor.get_by_label("Case 1 prompt").fill("Who are you?")
                editor.get_by_label("Case 1 expected answer").fill("A helper")
                editor.get_by_label("Case 1 tags").fill("identity")
                editor.get_by_role("button", name="Add case").click()
                editor.get_by_label("Case 2 ID").fill("warm")
                editor.get_by_label("Case 2 prompt").fill("Warm up")
                editor.get_by_label("Case 2 expected answer").fill("Ready")
                editor.get_by_label("Case 2 phase").select_option("warmup")
                editor.get_by_role("button", name="Move case 2 up").click()
                with page.expect_response("**/api/workload_preview") as result:
                    editor.get_by_role("button", name="Preview workload").click()
                assert result.value.ok, result.value.text()
                assert result.value.json()["plan"]["warmup"] == 1
                with page.expect_response("**/api/workload_save") as result:
                    editor.get_by_role("button", name="Save workload").click()
                v1 = result.value.json()
                assert v1["version"] == 1 and [c["id"] for c in v1["cases"]] == [
                    "warm",
                    "case-1",
                ]
                page.get_by_label("Search workloads").fill("support")
                row = page.locator(".workload-entry").filter(
                    has_text="Support questions"
                )
                expect(row).to_be_visible()
                row.get_by_role("button", name="Edit", exact=True).click()
                editor.get_by_label("Case 2 prompt").fill("Changed question")
                with page.expect_response("**/api/workload_preview") as result:
                    editor.get_by_role("button", name="Preview workload").click()
                assert result.value.json()["plan"]["version"] == 2
                with page.expect_response("**/api/workload_save") as result:
                    editor.get_by_role("button", name="Save workload").click()
                v2 = result.value.json()
                assert (
                    v2["parent_id"] == v1["id"]
                    and v2["cases"][1]["prompt"] == "Changed question"
                )
                row = page.locator(".workload-entry").filter(
                    has_text="Support questions"
                )
                row.get_by_role("button", name="History").click()
                history = page.locator(".workload-history")
                expect(
                    history.get_by_text("Support questions · version 1")
                ).to_be_visible()
                expect(
                    history.get_by_text("Support questions · version 2")
                ).to_be_visible()
                with page.expect_response("**/api/workload_export") as result:
                    history.locator(".compact-row").filter(
                        has_text="version 1"
                    ).get_by_role("button", name="Export").click()
                exported = result.value.json()
                assert exported["cases"][1]["prompt"] == "Who are you?"
                row.get_by_role("button", name="Archive").click()
                expect(
                    page.locator(".workload-entry").filter(has_text="Support questions")
                ).to_have_count(0)
                page.get_by_label("Show archived").check()
                row = page.locator(".workload-entry").filter(
                    has_text="Support questions"
                )
                expect(row.get_by_text("Archived")).to_be_visible()
                row.get_by_role("button", name="Restore").click()
                expect(row.get_by_text("Active")).to_be_visible()
                row.get_by_role("button", name="Clone").click()
                expect(editor.get_by_label("Workload name")).to_have_value(
                    "Support questions copy"
                )
                editor.get_by_label("Import workload JSON").set_input_files(
                    {
                        "name": "invalid.json",
                        "mimeType": "application/json",
                        "buffer": b"{",
                    }
                )
                expect(editor.get_by_role("alert")).to_be_visible()
                expect(editor.get_by_label("Workload name")).to_have_value(
                    "Support questions copy"
                )
                editor.get_by_label("Import workload JSON").set_input_files(
                    {
                        "name": "saved.json",
                        "mimeType": "application/json",
                        "buffer": json.dumps(exported).encode(),
                    }
                )
                expect(editor.get_by_label("Workload name")).to_have_value(
                    "Support questions"
                )
                expect(editor.get_by_label("Case 2 prompt")).to_have_value(
                    "Who are you?"
                )
                with page.expect_response("**/api/workload_preview") as result:
                    editor.get_by_role("button", name="Preview workload").click()
                assert (
                    result.value.json()["plan"]["workload"]["provenance"]["id"]
                    == v1["id"]
                )
                editor.get_by_role("button", name="Remove case 1").click()
                expect(editor.get_by_label("Case 1 prompt")).to_have_value(
                    "Who are you?"
                )
                expect(
                    editor.get_by_role("button", name="Save workload")
                ).to_have_count(0)
                page.get_by_label("Filter by workload tag").select_option("held-out")
                expect(
                    page.locator(".workload-entry").filter(has_text="Support questions")
                ).to_be_visible()
                page.get_by_label("Search workloads").fill("no such match")
                expect(page.get_by_text("No matching workloads")).to_be_visible()
                page.get_by_label("Search workloads").fill("")
                page.set_viewport_size({"width": 768, "height": 900})
                expect(editor).to_be_visible()
                if os.getenv("LORAFACTORY_SCREENSHOTS"):
                    Path(os.environ["LORAFACTORY_SCREENSHOTS"]).mkdir(
                        parents=True, exist_ok=True
                    )
                    page.screenshot(
                        path=str(
                            Path(os.environ["LORAFACTORY_SCREENSHOTS"])
                            / "workloads.png"
                        ),
                        full_page=True,
                    )
                assert not errors, errors
                browser.close()
            print(
                "Workload curation, immutable versions, history, archive, restore and JSON import/export passed in Chromium."
            )
        finally:
            stop_child(process)


if __name__ == "__main__":
    main()
