"""Offline UI and MCP check using a retained real benchmark workspace.

Usage: `uv run --locked --extra ml python tests/browser_comparison_check.py PATH_TO_DATA_DIR`.
Make the fixture first with `scripts/check_benchmark_pair.py`; this test copies
it to temporary storage and does not submit training or inference jobs.
The optional LORAFACTORY_TEST_CHROMIUM selects a Chromium executable.
"""

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from playwright.sync_api import sync_playwright

from lorafactory.catalog import Catalog
from lorafactory.store import Store

TOKEN = "disposable-browser-test-token"


def start_server(root, port):
    env = {
        **os.environ,
        "PATH": str(root / "no-executables"),
        "LORAFACTORY_MCP_TOKEN": TOKEN,
        "LORAFACTORY_MCP_SCOPES": "read,write,run",
    }
    assert shutil.which("node", path=env["PATH"]) is None, (
        "The application test PATH must not contain Node.js"
    )
    source = (
        "import sys,uvicorn; from lorafactory.main import create_app; "
        'uvicorn.run(create_app(sys.argv[1],True,sys.argv[3],["read","write","run"]), '
        'host="127.0.0.1",port=int(sys.argv[2]),log_level="error")'
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", source, str(root), str(port), TOKEN],
        cwd=root,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(150):
        if proc.poll() is not None:
            raise RuntimeError(f"Test server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=0.5):
                return proc
        except (urllib.error.URLError, TimeoutError):
            time.sleep(0.1)
    proc.terminate()
    raise RuntimeError("Test server failed to start")


def stop_server(proc):
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def mcp_preview(origin, params):
    body = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "benchmark_preview", "arguments": {"params": params}},
        }
    ).encode()
    request = urllib.request.Request(
        origin + "/mcp",
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            "Authorization": "Bearer " + TOKEN,
        },
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        result = json.load(response)["result"]
    if result.get("isError"):
        raise AssertionError(result)
    return result["structuredContent"]


def main():
    fixture = Path(sys.argv[1]).resolve()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    origin = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory(prefix="lorafactory-browser-comparison-") as tmp:
        root = Path(tmp) / "data"
        shutil.copytree(fixture, root)
        store = Store(root)
        # Managed replicas move with the copied fixture. The catalogue stores
        # absolute paths, so rebase these in the temporary copy before use.
        with store.db(True) as db:
            for replica in db.execute(
                "SELECT id FROM catalog_replicas WHERE linked=0"
            ).fetchall():
                replica_path = root / "artifacts" / replica["id"]
                if replica_path.exists():
                    db.execute(
                        "UPDATE catalog_replicas SET path=? WHERE id=?",
                        (str(replica_path), replica["id"]),
                    )
        experiments = store.list("benchmark_experiment")
        if not experiments:
            raise RuntimeError("Fixture has no experiment")
        experiment = experiments[0]
        facts = store.call("benchmark_comparison", {"id": experiment["id"]})["facts"]
        assert facts, "Fixture needs actual scored observations"
        base_id = experiment["spec"]["bases"][0]["id"]
        adapter_id = experiment["spec"]["adapters"][0]["id"]
        workload_id = experiment["spec"]["workloads"][0]["id"]
        catalog = Catalog(store)
        original_adapter = catalog.get_asset(adapter_id)
        adapter_path = catalog.resolve_verified(
            adapter_id, original_adapter["manifest_digest"]
        )["path"]
        unprobed = catalog.import_local(
            adapter_path,
            "adapter",
            name="Unprobed test adapter",
            metadata={"target_base_id": base_id},
        )["id"]
        spec = {
            "bases": [{"id": base_id}],
            "engines": [{"id": "transformers-local"}],
            "workloads": [{"id": workload_id}],
            "adapters": [{"id": adapter_id}],
            "repetitions": 3,
        }
        proc = start_server(root, port)
        try:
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
                page.locator("nav button").filter(has_text="Experiments").click()
                page.get_by_label("Base model").select_option(base_id)
                page.get_by_label("Adapter Optional.", exact=False).select_option(
                    adapter_id
                )
                page.get_by_label("Workload").first.select_option(workload_id)
                with page.expect_response(
                    lambda r: r.url.endswith("/api/benchmark_preview")
                ) as received:
                    page.get_by_role("button", name="Preview combinations").click()
                ui_plan = received.value.json()
                mcp_plan = mcp_preview(origin, spec)
                assert ui_plan["cells"] == mcp_plan["cells"]
                assert ui_plan["counts"] == mcp_plan["counts"]
                page.get_by_text(
                    f"{ui_plan['counts']['eligible_cells']} eligible", exact=False
                ).wait_for()
                page.get_by_label("Adapter Optional.", exact=False).select_option(
                    unprobed
                )
                with page.expect_response(
                    lambda r: r.url.endswith("/api/benchmark_preview")
                ) as received:
                    page.get_by_role("button", name="Preview combinations").click()
                blocked_plan = received.value.json()
                blocked_spec = {**spec, "adapters": [{"id": unprobed}]}
                assert (
                    blocked_plan["cells"] == mcp_preview(origin, blocked_spec)["cells"]
                )
                excluded = [
                    cell for cell in blocked_plan["cells"] if not cell["eligible"]
                ]
                assert len(excluded) == 1 and excluded[0]["reason"]
                page.get_by_text(excluded[0]["reason"]).wait_for()
                page.locator("nav button").filter(has_text="Results").click()
                page.locator("label").filter(has_text="Experiment").locator(
                    "select"
                ).select_option(experiment["id"])

                try:
                    page.locator("perspective-viewer-datagrid").wait_for(timeout=10000)
                except Exception:
                    print(
                        "PAGE",
                        page.locator("body").inner_text(),
                        "ERRORS",
                        errors,
                        flush=True,
                    )
                    raise
                with page.expect_response(
                    lambda r: r.url.endswith("/api/benchmark_comparison")
                ):
                    page.get_by_label("Baseline").select_option(adapter_id)
                page.locator("perspective-viewer-datagrid").wait_for()
                page.locator("perspective-viewer").evaluate(
                    'v => v.restore({plugin: "Y Bar", columns: ["value"], group_by: ["adapter"], filter: [["eligible", "==", true]]})'
                )
                page.locator("perspective-viewer-d3fc-ybar svg").first.wait_for()
                with page.expect_response(
                    lambda r: r.url.endswith("/api/analysis_comparison")
                ) as received:
                    page.get_by_role("button", name="Calculate analysis").click()
                first_analysis = received.value.json()
                assert "groups" in first_analysis, first_analysis
                page.locator("perspective-viewer").evaluate(
                    'v => v.restore({plugin: "Y Bar", columns: ["value"], group_by: ["condition_id"], filter: [["eligible", "==", true]]})'
                )
                with page.expect_response(
                    lambda r: r.url.endswith("/api/analysis_comparison")
                ) as received:
                    page.get_by_role("button", name="Calculate analysis").click()
                second_analysis = received.value.json()
                assert {f["trial_id"] for f in first_analysis["facts"]} == {
                    f["trial_id"] for f in second_analysis["facts"]
                }
                assert {
                    (p["trial_id"], p["control_trial_id"])
                    for p in first_analysis["paired"]["pairs"]
                } == {
                    (p["trial_id"], p["control_trial_id"])
                    for p in second_analysis["paired"]["pairs"]
                }
                visible = page.locator("perspective-viewer").evaluate(
                    "async v => (await v.getView()).to_json()"
                )
                for group in second_analysis["groups"]:
                    key = group["dimensions"]["condition_id"]
                    displayed = next(
                        r["value"] for r in visible if r["__ROW_PATH__"] == [key]
                    )
                    assert abs(displayed - group["task_success"]) < 1e-7, (
                        visible,
                        group,
                    )
                for key in ("passed", "expected", "trials"):
                    assert sum(group[key] for group in first_analysis["groups"]) == sum(
                        group[key] for group in second_analysis["groups"]
                    )
                page.locator("perspective-viewer").evaluate(
                    'v => v.restore({plugin: "Y Bar", columns: ["value"], group_by: ["adapter"], filter: [["eligible", "==", true]]})'
                )
                page.get_by_label("View name").fill("Offline saved chart")
                page.get_by_role("button", name="Save view").click()
                page.get_by_text("Comparison view saved.").wait_for()
                selected = (
                    page.get_by_label("Saved comparison")
                    .locator("option", has_text="Offline saved chart")
                    .get_attribute("value")
                )
                assert selected
                browser.close()
            stop_server(proc)
            proc = start_server(root, port)
            with sync_playwright() as p:
                browser = p.chromium.launch(
                    headless=True,
                    executable_path=os.getenv("LORAFACTORY_TEST_CHROMIUM") or None,
                )
                page = browser.new_page()
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.on(
                    "response",
                    lambda response: (
                        errors.append(f"{response.status} {response.url}")
                        if response.status >= 400
                        else None
                    ),
                )
                page.route("**/*", guard)
                page.goto(origin + "/")
                page.locator("nav button").filter(has_text="Results").click()
                page.get_by_label("Saved comparison").locator(
                    f'option[value="{selected}"]'
                ).wait_for(state="attached")
                page.get_by_label("Saved comparison").select_option(selected)
                page.locator("perspective-viewer-d3fc-ybar svg").first.wait_for()
                layout = page.locator("perspective-viewer").evaluate("v => v.save()")
                assert layout["plugin"] == "Y Bar" and layout["group_by"] == ["adapter"]
                assert layout["filter"] == [["eligible", "==", True]]
                assert page.get_by_label("Metric").input_value() == "task_success"
                assert page.get_by_label("Baseline").input_value() == adapter_id
                assert (
                    page.locator("label")
                    .filter(has_text="Experiment")
                    .locator("select")
                    .input_value()
                    == experiment["id"]
                )
                assert not errors, errors
                assert not blocked, blocked
                browser.close()
            print(
                "Real comparison preview agrees with MCP; offline grid and saved chart restored after restart"
            )
        finally:
            stop_server(proc)


if __name__ == "__main__":
    main()
