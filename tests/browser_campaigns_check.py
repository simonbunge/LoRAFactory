"""Exercise bulk campaign review and progress with controlled service responses.

The UI and server are real. Campaign planning and job execution are simulated
here, and backend campaign tests cover durable scheduling and approval gates.
"""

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
    with tempfile.TemporaryDirectory(prefix="lorafactory-campaign-ui-") as root:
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
            with sync_playwright() as api:
                browser = api.chromium.launch(
                    headless=True,
                    executable_path=os.getenv("LORAFACTORY_TEST_CHROMIUM") or None,
                )
                page = browser.new_page(viewport={"width": 1440, "height": 1000})
                page.set_default_timeout(10000)
                errors = []
                requests = []
                campaigns = []
                assets = [
                    {
                        "id": "base-1",
                        "name": "Server base one",
                        "kind": "model",
                        "replica": {"status": "verified"},
                    },
                    {
                        "id": "base-2",
                        "name": "Server base two",
                        "kind": "model",
                        "replica": {"status": "verified"},
                    },
                    {
                        "id": "adapter-1",
                        "name": "Approved adapter",
                        "kind": "adapter",
                        "replica": {"status": "verified"},
                    },
                ]
                records = [
                    {"id": "spec-1", "kind": "specialist", "name": "Support"},
                    {"id": "spec-2", "kind": "specialist", "name": "Coding"},
                    {
                        "id": "trainer-1",
                        "kind": "installation",
                        "role": "trainer",
                        "status": "verified",
                        "recipe": {"name": "Server trainer", "device": "mlx"},
                    },
                ]
                workload = {
                    "id": "work-1",
                    "name": "Quality suite",
                    "mode": "custom_prompt",
                    "cases": [{"id": "q", "prompt": "hello", "expected": "ok"}],
                    "version": 1,
                }
                remote = {
                    "id": "remote-1",
                    "name": "Remote worker",
                    "status": "online",
                    "capacity": {"cpu": 1, "ram": 1, "disk": 1, "gpu": 0},
                }
                page.on("pageerror", lambda error: errors.append(str(error)))

                def route_api(route):
                    name = route.request.url.split("/")[-1]
                    params = route.request.post_data_json or {}
                    requests.append((name, params))
                    if name == "state":
                        response = route.fetch()
                        body = response.json()
                        body["records"] += records
                        body["workers"].append(remote)
                        if campaigns:
                            body["jobs"].append(
                                {"id": "job-1", "status": "running", "progress": 0.25}
                            )
                    elif name == "catalog_list":
                        body = {"assets": assets}
                    elif name == "workload_list":
                        body = {
                            "items": [
                                {
                                    "series_id": "series:work-1",
                                    "head_id": "work-1",
                                    "archived": False,
                                    "current": workload,
                                    "version_count": 1,
                                }
                            ]
                        }
                    elif name == "engine_list":
                        body = {
                            "root": str(Path(root) / "engines"),
                            "installations": [],
                            "servers": [
                                {
                                    "id": "local-engine",
                                    "name": "Server engine",
                                    "engine": "llama.cpp",
                                    "status": "running",
                                    "endpoint": "http://127.0.0.1:18081",
                                }
                            ],
                            "defaults": {},
                        }
                    elif name == "remote_inventory":
                        body = {
                            "installations": [
                                {
                                    "id": "other-machine",
                                    "role": "trainer",
                                    "status": "verified",
                                    "recipe": {
                                        "name": "Other machine",
                                        "device": "mlx",
                                    },
                                }
                            ]
                        }
                    elif name == "campaign_list":
                        body = {"campaigns": campaigns}
                    elif name == "campaign_preview":
                        entries = []
                        for index, item in enumerate(params["entries"]):
                            training = bool(item.get("specialist_id"))
                            dependent = training and bool(item.get("workload_ids"))
                            trials = (
                                2
                                * len(item.get("workload_ids", []))
                                * item.get("repetitions", 1)
                            )
                            entries.append(
                                {
                                    "index": index,
                                    "input": item,
                                    "kind": "training_and_benchmark"
                                    if dependent
                                    else "training"
                                    if training
                                    else "benchmark",
                                    "eligible": True,
                                    "reasons": [],
                                    "estimated_jobs": (1 if training else 0)
                                    + (1 + trials if trials else 0),
                                    "training": {"preset": item.get("preset")}
                                    if training
                                    else None,
                                    "benchmark": {"trials": trials}
                                    if item.get("workload_ids")
                                    else None,
                                    "dependencies": [
                                        "training",
                                        "adapter approval",
                                        "activation probe",
                                        "benchmark trials",
                                    ]
                                    if dependent
                                    else ["benchmark trials"]
                                    if not training
                                    else ["training"],
                                }
                            )
                        body = {
                            "plan": {
                                "name": params["name"],
                                "entries": entries,
                                "job_budget": params["job_budget"],
                                "total_jobs": sum(e["estimated_jobs"] for e in entries),
                            },
                            "digest": "review-hash",
                        }
                    elif name == "campaign_submit":
                        assert params["digest"] == "review-hash"
                        campaigns[:] = [
                            {
                                "id": "campaign-1",
                                "name": params["name"],
                                "status": "running",
                                "created": 1,
                                "entries": [
                                    {
                                        "input": item,
                                        "status": "running",
                                        "phase": "training",
                                        "training_job_id": "job-1",
                                    }
                                    for item in params["entries"]
                                ],
                                "job_budget": params["job_budget"],
                            }
                        ]
                        body = campaigns[0]
                    elif name == "campaign_get":
                        body = campaigns[0]
                    elif name == "campaign_cancel":
                        campaigns[0]["status"] = "cancelled"
                        campaigns[0]["entries"][0].update(
                            status="cancelled", error="Stopped by operator"
                        )
                        body = campaigns[0]
                    else:
                        route.continue_()
                        return
                    route.fulfill(status=200, json=body)

                page.route("**/api/**", route_api)
                page.goto(origin)
                page.get_by_label("Execution worker").select_option("remote-1")
                page.get_by_role("button", name="Bulk jobs", exact=True).click()
                expect(
                    page.get_by_role("heading", name="Bulk jobs", exact=True)
                ).to_be_visible()
                expect(
                    page.get_by_text("server's local hardware", exact=False)
                ).to_be_visible()
                form = page.locator(".campaigns-page form")
                form.get_by_label("Campaign name").fill("Bulk fixture")
                form.get_by_label("Base models").select_option(["base-1", "base-2"])
                form.get_by_label("Specialists", exact=True).select_option(
                    ["spec-1", "spec-2"]
                )
                form.get_by_label("Trainer", exact=True).select_option("cpu_reference")
                form.get_by_role("button", name="Add variation").click()
                form.get_by_label("Variation 2 rank").fill("8")
                form.get_by_label("Job budget").fill("3")
                with page.expect_response("**/api/campaign_preview") as result:
                    form.get_by_role("button", name="Review campaign").click()
                assert result.value.ok, result.value.text()
                training_only = [
                    p for name, p in requests if name == "campaign_preview"
                ][-1]
                assert len(training_only["entries"]) == 8
                assert all(
                    "specialist_id" in item and "workload_ids" not in item
                    for item in training_only["entries"]
                )
                form.get_by_label("Run benchmarks").check()
                form.get_by_label("Existing adapters").select_option("adapter-1")
                form.get_by_label("Workloads", exact=True).select_option("work-1")
                expect(
                    form.get_by_label("Server engine").locator(
                        "option[value='server:local-engine']"
                    )
                ).to_have_count(1)
                form.get_by_label("Server engine").select_option("transformers-local")
                form.get_by_label("Repetitions").fill("2")
                with page.expect_response("**/api/campaign_preview") as result:
                    form.get_by_role("button", name="Review campaign").click()
                assert result.value.ok, result.value.text()
                sent = [p for name, p in requests if name == "campaign_preview"][-1]
                assert len(sent["entries"]) == 10
                assert {e["base_id"] for e in sent["entries"]} == {"base-1", "base-2"}
                assert {
                    e["specialist_id"] for e in sent["entries"] if "specialist_id" in e
                } == {"spec-1", "spec-2"}
                assert {
                    e["preset"]["rank"] for e in sent["entries"] if "specialist_id" in e
                } == {4, 8}
                assert all(
                    e.get("engine_id") == "transformers-local" for e in sent["entries"]
                )
                expect(page.get_by_text("Over budget", exact=True)).to_be_visible()
                expect(
                    page.get_by_role("button", name="Submit reviewed campaign")
                ).to_be_disabled()
                form.get_by_label("Job budget").fill("100")
                expect(
                    page.get_by_role("heading", name="Campaign review")
                ).to_have_count(0)
                with page.expect_response("**/api/campaign_preview") as result:
                    form.get_by_role("button", name="Review campaign").click()
                assert result.value.ok
                expect(page.get_by_text("Within budget", exact=True)).to_be_visible()
                expect(
                    page.get_by_text("adapter approval", exact=False).first
                ).to_be_visible()
                screenshot_dir = os.getenv("LORAFACTORY_SCREENSHOTS")
                if screenshot_dir:
                    Path(screenshot_dir).mkdir(parents=True, exist_ok=True)
                    page.screenshot(
                        path=str(Path(screenshot_dir) / "bulk-jobs-desktop.png"),
                        full_page=True,
                    )
                with page.expect_response("**/api/campaign_submit") as result:
                    page.get_by_role("button", name="Submit reviewed campaign").click()
                assert result.value.ok
                progress = page.locator("#campaign-progress")
                expect(
                    progress.get_by_text("running", exact=True).first
                ).to_be_visible()
                expect(
                    progress.get_by_role(
                        "button", name="Job job-1 · running · 25%"
                    ).first
                ).to_be_visible()
                page.once("dialog", lambda dialog: dialog.accept())
                with page.expect_response("**/api/campaign_cancel") as result:
                    progress.get_by_role(
                        "button", name="Stop", exact=True
                    ).first.click()
                assert result.value.ok
                expect(
                    progress.get_by_text("cancelled", exact=True).first
                ).to_be_visible()
                expect(
                    progress.get_by_text("Stopped by operator").first
                ).to_be_visible()
                form.get_by_label("Train specialists").uncheck()
                with page.expect_response("**/api/campaign_preview") as result:
                    form.get_by_role("button", name="Review campaign").click()
                assert result.value.ok, result.value.text()
                benchmark_only = [
                    p for name, p in requests if name == "campaign_preview"
                ][-1]
                assert len(benchmark_only["entries"]) == 2
                assert all(
                    "adapter_id" in item and "specialist_id" not in item
                    for item in benchmark_only["entries"]
                )
                page.set_viewport_size({"width": 768, "height": 900})
                expect(
                    page.get_by_role("heading", name="Bulk jobs", exact=True)
                ).to_be_visible()
                if screenshot_dir:
                    page.screenshot(
                        path=str(Path(screenshot_dir) / "bulk-jobs-tablet.png"),
                        full_page=True,
                    )
                assert not any(
                    name in ("remote_preview", "remote_execute") for name, _ in requests
                )
                assert not errors, errors
                browser.close()
            print(
                "Bulk campaign selection, review, budget, central target, progress and cancellation passed with simulated services."
            )
        finally:
            stop_child(process)


if __name__ == "__main__":
    main()
