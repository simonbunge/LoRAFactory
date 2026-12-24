"""Verify the worker inventory in Chromium with controlled hardware reports.

The service and browser are real. Worker telemetry and the probe response are
fixtures so the test does not depend on a GPU or other machines.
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

from playwright.sync_api import expect, sync_playwright

from lorafactory.runner import stop_child

GIB = 1024**3
WORKERS = [
    {
        "id": "local",
        "name": "Studio",
        "platform": "macOS 15 arm64",
        "arch": "arm64",
        "status": "online",
        "python": "3.12",
        "heartbeat": 1760000000,
        "memory": 64 * GIB,
        "cpu": {"model": "Apple M1 Max", "logical": 10, "physical": 8},
        "accelerators": [
            {
                "id": "metal:0",
                "name": "Apple M1 Max",
                "backend": "metal",
                "memory": 64 * GIB,
                "memory_type": "unified",
            }
        ],
        "capacity": {"cpu": 10, "ram": 32 * GIB, "disk": 128 * GIB, "gpu": 1},
        "telemetry": {
            "memory_available": 32 * GIB,
            "disk_available": 128 * GIB,
            "disk_total": 256 * GIB,
            "gpu": [{"id": "metal:0", "memory_free": 28 * GIB}],
        },
        "runtimes": {"python": "3.12", "mlx": "0.30"},
        "isolation": ["native trusted subprocess"],
        "snapshot_id": "snapshot-local",
        "installations": [
            {
                "id": "install-1",
                "engine": "llama.cpp",
                "tag": "b13678",
                "status": "verified",
            }
        ],
        "reservations": [
            {"id": "job-one", "kind": "job", "resources": {"ram": GIB, "gpu": 1}}
        ],
    },
    {
        "id": "gpu-host",
        "name": "CUDA Tower",
        "platform": "Linux x86-64",
        "arch": "x86_64",
        "status": "online",
        "memory": 32 * GIB,
        "cpu": {"model": "Example CPU", "logical": 16},
        "accelerators": [
            {
                "id": "cuda:0",
                "name": "Example GPU",
                "backend": "cuda",
                "memory": 24 * GIB,
                "memory_type": "dedicated",
                "driver": "555",
            }
        ],
        "capacity": {"cpu": 16, "ram": 24 * GIB, "disk": 1024 * GIB, "gpu": 1},
        "telemetry": {"gpu": []},
        "runtimes": {"torch": "2.8"},
        "capabilities": ["training", "benchmark"],
        "reservations": [],
        "user_id": "contributor-1",
    },
    {
        "id": "sleeping",
        "name": "Offline worker",
        "status": "offline",
        "platform": "Windows",
        "capacity": {},
    },
]
JOBS = [
    {
        "id": "job-one",
        "action": "factory_train",
        "status": "running",
        "worker": "local",
    },
    {
        "id": "job-two",
        "action": "benchmark_trial",
        "status": "queued",
        "worker": "gpu-host",
    },
]


def main():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    origin = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory(prefix="lorafactory-browser-fleet-") as root:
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
            for _ in range(100):
                if process.poll() is not None:
                    raise RuntimeError("Application exited during startup")
                try:
                    with urllib.request.urlopen(origin + "/", timeout=0.5):
                        break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(0.1)
            else:
                raise RuntimeError("Application did not respond")

            with sync_playwright() as playwright:
                browser = playwright.chromium.launch(
                    headless=True,
                    executable_path=os.getenv("LORAFACTORY_TEST_CHROMIUM") or None,
                )
                page = browser.new_page(viewport={"width": 1440, "height": 1000})
                page.set_default_timeout(10000)
                errors = []
                requests = []
                page.on("pageerror", lambda error: errors.append(str(error)))

                def state(route):
                    response = route.fetch()
                    result = response.json()
                    result.update(workers=WORKERS, jobs=JOBS)
                    route.fulfill(response=response, json=result)

                def worker_probe(route):
                    request = route.request.post_data_json
                    requests.append(request)
                    route.fulfill(
                        status=200, json={"id": "probe-job", "status": "queued"}
                    )

                page.route("**/api/state", state)
                page.route("**/api/worker_probe", worker_probe)
                page.goto(origin + "/#workers")
                expect(
                    page.get_by_role("heading", name="Workers", exact=True)
                ).to_be_visible()
                studio = page.get_by_role("article", name="Worker Studio")
                tower = page.get_by_role("article", name="Worker CUDA Tower")
                offline = page.get_by_role("article", name="Worker Offline worker")
                expect(
                    studio.get_by_text("Shared system memory", exact=False)
                ).to_be_visible()
                expect(
                    studio.get_by_text("28 GiB available", exact=False)
                ).to_be_visible()
                expect(tower.get_by_text("Device memory", exact=False)).to_be_visible()
                expect(tower.get_by_text("Driver 555", exact=False)).to_be_visible()
                tower.get_by_text("Hardware and software details").click()
                expect(tower.get_by_text("training", exact=True)).to_be_visible()
                expect(
                    offline.get_by_role("button", name="Select for work")
                ).to_be_disabled()
                studio.get_by_text("Hardware and software details").click()
                expect(studio.get_by_text("snapshot-local")).to_be_visible()
                expect(studio.get_by_text("llama.cpp · b13678")).to_be_visible()
                expect(studio.get_by_text("0.30", exact=False)).to_be_visible()
                studio.get_by_text("Assigned work and reservations").click()
                expect(studio.get_by_text("factory_train", exact=False)).to_be_visible()
                expect(studio.get_by_text("ram: 1.0 GiB", exact=False)).to_be_visible()
                tower.get_by_role("button", name="Select for work").click()
                expect(
                    tower.get_by_role("button", name="Selected for work")
                ).to_be_disabled()
                tower.get_by_role("button", name="Probe", exact=True).click()
                assert requests[-1]["worker_id"] == "gpu-host"
                page.get_by_label("Search workers").fill("cuda")
                expect(
                    page.get_by_role("article", name="Worker CUDA Tower")
                ).to_be_visible()
                expect(page.get_by_role("article", name="Worker Studio")).to_have_count(
                    0
                )
                page.get_by_label("Search workers").clear()
                page.get_by_label("Worker status").select_option("offline")
                expect(
                    page.get_by_role("article", name="Worker Offline worker")
                ).to_be_visible()
                expect(
                    page.get_by_role("article", name="Worker CUDA Tower")
                ).to_have_count(0)
                page.get_by_label("Worker status").select_option("all")
                screenshot_dir = os.getenv("LORAFACTORY_SCREENSHOTS")
                if screenshot_dir:
                    Path(screenshot_dir).mkdir(parents=True, exist_ok=True)
                    page.screenshot(
                        path=str(Path(screenshot_dir) / "workers-desktop.png"),
                        full_page=True,
                    )
                page.set_viewport_size({"width": 768, "height": 900})
                expect(
                    page.get_by_role("heading", name="Workers", exact=True)
                ).to_be_visible()
                assert page.evaluate(
                    "document.documentElement.scrollWidth <= window.innerWidth"
                )
                if screenshot_dir:
                    page.screenshot(
                        path=str(Path(screenshot_dir) / "workers-compact.png"),
                        full_page=True,
                    )
                page.set_viewport_size({"width": 390, "height": 844})
                assert page.evaluate(
                    "document.documentElement.scrollWidth <= window.innerWidth"
                )
                page.get_by_role("button", name="Open Users").click()
                expect(
                    page.get_by_role("heading", name="Users", exact=True)
                ).to_be_visible()
                assert not errors, errors
                page.unroute_all(behavior="wait")
                browser.close()
            print(
                "Worker inventory, hardware, selection, filters and enrollment navigation passed."
            )
        finally:
            stop_child(process)


if __name__ == "__main__":
    main()
