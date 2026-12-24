"""Drive a member's real CPU training and benchmark from a browser on loopback."""

import json
import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack
from pathlib import Path

import httpx
from playwright.sync_api import expect, sync_playwright

from lorafactory.catalog import Catalog
from lorafactory.ml_cli import fixture
from lorafactory.runner import stop_child
from lorafactory.store import Store


def inputs(store):
    fixture(store.imports / "base")
    catalog = Catalog(store)
    model = catalog.import_local(
        str(store.imports / "base"), "model", name="Synthetic GPT-2"
    )
    source = store.imports / "training.jsonl"
    source.write_text(
        "\n".join(
            json.dumps(dict(prompt="question " + word, completion="yes"))
            for word in ("one", "two", "three")
        ),
        encoding="utf-8",
    )
    selection = {"dataset_id": catalog.import_local(str(source), "dataset")["id"]}
    inspected = store.command("data_inspect", selection)
    prepared = store.command(
        "data_prepare", {**selection, "expected_digest": inspected["digest"]}
    )["data"]
    mix = store.command(
        "mix_create", {"items": [{"data_id": prepared["id"]}], "draws": 3}
    )["mix"]
    workload = store.command(
        "benchmark_workload_create",
        {
            "name": "Held out",
            "cases": [
                {"id": "one", "prompt": "hello", "expected": "yes", "max_new_tokens": 1}
            ],
        },
    )
    return model["id"], mix["id"], workload["id"]


def wait_for(check, timeout=120):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            result = check()
            if result:
                return result
        except httpx.ConnectError:
            pass
        time.sleep(0.2)
    raise TimeoutError("Timed out waiting for " + check.__name__)


def launch(services, module, args, env):
    process = subprocess.Popen(
        [sys.executable, "-m", module, *args],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    services.callback(stop_child, process)


def exercise(page, portal, credential, store, account, data):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from _fixture_approvals import review_store_outputs

    model, mix, workload = data
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.set_default_timeout(30000)
    page.goto(portal)
    page.get_by_label("Access token").fill(credential)
    page.get_by_role("button", name="Sign in").click()
    page.get_by_role("heading", name="Overview").wait_for()
    selector = page.get_by_label("Execution worker")
    selector.locator('option[value="member-worker"]').wait_for(state="attached")
    expect(selector.locator('option[value="local"]')).to_have_count(0)
    selector.select_option("member-worker")
    nav = page.locator("nav")
    expect(nav.get_by_role("button", name="Bulk jobs")).to_have_count(0)

    def visit(name):
        nav.get_by_role("button", name=name, exact=True).click()
        page.get_by_role("heading", name=name, exact=True).wait_for()

    def dispatch(label, operation):
        with page.expect_response(portal + "/api/remote_execute") as response:
            page.get_by_role("button", name=label, exact=True).click()
            # The frozen experiment already resides on the worker. Launch
            # sends its ID and needs no second copy of the same files.
            if operation != "benchmark_launch":
                dialog = page.get_by_role(
                    "dialog", name=re.compile("Send inputs to member-worker")
                )
                expect(dialog).to_contain_text(operation, timeout=20000)
                dialog.get_by_role("button", name="Approve transfer").click()
        assert response.value.ok, response.value.text()
        assert response.value.request.post_data_json["operation"] == operation
        job_id = response.value.json()["id"]

        def completed():
            job = store.job(job_id)
            assert (
                job["worker"] == "member-worker" and job["actor"] == "user:" + account
            )
            if job["status"] in ("queued", "running"):
                return None
            assert job["status"] == "succeeded", (
                operation,
                job["message"],
                job.get("error"),
            )
            return job

        return wait_for(completed)

    visit("Factory")
    expect(page.get_by_role("heading", name="Prepare training data")).to_have_count(0)
    form = page.locator("form").filter(has_text="Preview jobs")
    form.get_by_label("Target models").select_option(model)
    form.get_by_label("Training mix").select_option(mix)
    form.locator("select").filter(
        has=page.locator("option[value=cpu_reference]")
    ).select_option("cpu_reference")
    form.get_by_label("Training steps").fill("1")
    form.get_by_label("Checkpoint interval").fill("1")
    form.get_by_label("Maximum length").fill("64")
    dispatch("Preview jobs", "factory_preview")
    trained = dispatch("Launch eligible jobs", "factory_launch")
    visit("Approvals")
    output = next(
        a["id"] for a in trained["result"]["assets"] if a["kind"] == "adapter"
    )
    expect(page.get_by_role("article", name="Adapter " + output)).to_be_visible()
    expect(page.get_by_role("button", name="Approve selected")).to_have_count(0)
    review_store_outputs(store, [trained["id"]], "adapter", 1)

    visit("Library")
    page.locator(".tabs button").filter(has_text="Adapters").click()
    page.get_by_role("button", name=re.compile("Details")).click()
    page.get_by_role("dialog").get_by_label("Base model").select_option(model)
    dispatch("Run probe", "benchmark_probe")
    page.get_by_role("button", name="Close", exact=True).click()

    visit("Experiments")
    page.get_by_label("Base model").select_option(model)
    page.get_by_label("Adapter Optional.", exact=False).select_option(output)
    page.get_by_label("Workload").first.select_option(workload)
    page.get_by_label("Repetitions").fill("1")
    dispatch("Preview combinations", "benchmark_preview")
    frozen = dispatch("Freeze plan", "benchmark_freeze")
    experiment_id = frozen["result"]["response"]["id"]
    trials = dispatch("Launch", "benchmark_launch")
    assert not store.command("benchmark_comparison", {"id": experiment_id})["facts"]
    visit("Approvals")
    expect(
        page.get_by_role("article", name=re.compile("^Benchmark trial "))
    ).to_have_count(2)
    review_store_outputs(store, [trials["id"]], "benchmark", 2)
    report = store.command("benchmark_comparison", {"id": experiment_id})
    assert len(report["facts"]) == 2 and report["comparison"]["count"] == 1
    assert not errors, errors


def run(root):
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        OMP_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        HF_HOME=str(root / "hf"),
    )
    store = Store(root / "centre")
    data = inputs(store)
    account = store.command("user_save", {"name": "Test contributor"})["id"]
    credential = store.command("account_issue", {"id": account})["token"]
    with ExitStack() as reserved:
        sockets = [reserved.enter_context(socket.socket()) for _ in range(3)]
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        ports = [str(sock.getsockname()[1]) for sock in sockets]
    owner, portal, machine = ["http://127.0.0.1:" + port for port in ports]
    with ExitStack() as services, httpx.Client(trust_env=False, timeout=15) as client:
        launch(
            services,
            "lorafactory.main",
            [
                "--data-dir",
                str(store.root),
                "--port",
                ports[0],
                "--user-port",
                ports[1],
                "--worker-port",
                ports[2],
            ],
            env,
        )
        wait_for(lambda: client.get(owner).is_success, 40)
        grant = (
            client.post(
                machine + "/device/authorize",
                json={"identity": "member-worker", "name": "Member worker"},
            )
            .raise_for_status()
            .json()
        )
        client.post(
            owner + "/api/device_approve",
            json={"code": grant["user_code"], "user_id": account},
        ).raise_for_status()
        token = (
            client.post(
                machine + "/device/token", json={"device_code": grant["device_code"]}
            )
            .raise_for_status()
            .json()["access_token"]
        )
        launch(
            services,
            "lorafactory.workers",
            ["member-worker", "--url", machine, "--data-dir", str(root / "worker")],
            {**env, "LORAFACTORY_WORKER_TOKEN": token},
        )

        def online():
            workers = (
                client.get(owner + "/api/state").raise_for_status().json()["workers"]
            )
            return any(
                w["id"] == "member-worker" and w["status"] == "online" for w in workers
            )

        wait_for(online, 60)
        with sync_playwright() as pw:
            browser = pw.chromium.launch(
                headless=True,
                executable_path=os.getenv("LORAFACTORY_TEST_CHROMIUM") or None,
            )
            page = browser.new_page(viewport={"width": 1280, "height": 900})
            try:
                exercise(page, portal, credential, store, account, data)
            except Exception:
                print(page.locator("body").inner_text()[-1600:], file=sys.stderr)
                raise
            finally:
                browser.close()
    print(
        "Member training, pending adapter, activation probe, paired benchmark and result approval passed."
    )


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="lorafactory-member-") as tmp:
        run(Path(tmp))
