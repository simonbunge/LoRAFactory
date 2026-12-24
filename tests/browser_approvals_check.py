"""Exercise review screens with real owner and authenticated member sessions.

The candidate records and model files are small synthetic fixtures. Both the
review service and its authorization rules run through the application API.
"""

import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import httpx
from playwright.sync_api import expect, sync_playwright

from lorafactory import accounts, approvals, users
from lorafactory.catalog import Catalog
from lorafactory.runner import stop_child
from lorafactory.store import Store


def unused_ports():
    sockets = [socket.socket(), socket.socket()]
    try:
        for sock in sockets:
            sock.bind(("127.0.0.1", 0))
        return [sock.getsockname()[1] for sock in sockets]
    finally:
        for sock in sockets:
            sock.close()


def candidate(store, actor, contributor, kind, output_id):
    job_id = uuid.uuid4().hex
    now = time.time()
    with store.db(True) as db:
        db.execute(
            """INSERT INTO jobs
               (id,action,payload,status,attempt,created,updated,dependencies,actor,worker)
               VALUES (?,?,?,'succeeded',1,?,?,'[]',?,?)""",
            (
                job_id,
                "factory_train" if kind == "adapter" else "benchmark_trial",
                json.dumps({"base_id": "fixture-base", "revision": "fixture-revision"}),
                now,
                now,
                actor,
                "fixture-worker",
            ),
        )
    job = store.job(job_id)
    with store.db(True) as db:
        return approvals.register_db(db, job, kind, output_id, contributor)


def wait_ready(process, owner_url, member_url):
    deadline = time.monotonic() + 35
    with httpx.Client(trust_env=False, timeout=2) as client:
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError("Test application exited during startup")
            try:
                if (
                    client.get(owner_url).is_success
                    and client.get(member_url).is_success
                ):
                    return
            except (httpx.ConnectError, httpx.ReadTimeout):
                pass
            time.sleep(0.1)
    raise TimeoutError("Owner and user portal did not start")


def main():
    owner_port, member_port = unused_ports()
    owner_url = f"http://127.0.0.1:{owner_port}"
    member_url = f"http://127.0.0.1:{member_port}"
    with tempfile.TemporaryDirectory(prefix="lorafactory-browser-approvals-") as temp:
        root = Path(temp)
        store = Store(root / "workspace")
        alice = users.handle(store, "user_save", {"name": "Alice"})
        bob = users.handle(store, "user_save", {"name": "Bob"})
        alice_token = accounts.handle(store, "account_issue", {"id": alice["id"]})[
            "token"
        ]
        bob_token = accounts.handle(store, "account_issue", {"id": bob["id"]})["token"]
        catalog = Catalog(store)

        def tiny_adapter(name):
            path = root / name
            path.mkdir()
            (path / "adapter_config.json").write_text('{"peft_type":"LORA"}')
            (path / "adapter_model.safetensors").write_bytes(b"fixture-only")
            return catalog.import_local(str(path), "adapter", name=name)

        alice_adapter = tiny_adapter("Alice adapter")
        bob_adapter = tiny_adapter("Bob adapter")
        trial = store.put(
            "benchmark_result",
            {
                "experiment_id": "fixture-experiment",
                "results": [{"case_id": "fixture", "output": "fixture output"}],
            },
        )
        store.put(
            "benchmark_score_pass",
            {"trial_id": trial["id"], "score": {"passed": 1, "expected": 1}},
        )
        other_trial = store.put(
            "benchmark_result",
            {
                "experiment_id": "other-fixture-experiment",
                "results": [{"case_id": "fixture", "output": "another output"}],
            },
        )
        candidate(
            store, "user:" + alice["id"], alice["id"], "adapter", alice_adapter["id"]
        )
        candidate(store, "user:" + alice["id"], alice["id"], "benchmark", trial["id"])
        candidate(store, "user:" + bob["id"], bob["id"], "adapter", bob_adapter["id"])
        candidate(store, "user:" + bob["id"], bob["id"], "benchmark", other_trial["id"])

        environment = {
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
        environment["PYTHONUNBUFFERED"] = "1"
        with (root / "server.log").open("w+") as server_log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "lorafactory.main",
                    "--data-dir",
                    str(store.root),
                    "--port",
                    str(owner_port),
                    "--user-port",
                    str(member_port),
                ],
                cwd=root,
                env=environment,
                stdout=server_log,
                stderr=subprocess.STDOUT,
            )
            try:
                wait_ready(process, owner_url, member_url)
                with sync_playwright() as playwright:
                    browser = playwright.chromium.launch(
                        headless=True,
                        executable_path=os.getenv("LORAFACTORY_TEST_CHROMIUM") or None,
                    )
                    errors = []

                    def open_member(token):
                        context = browser.new_context(
                            viewport={"width": 1280, "height": 900}
                        )
                        page = context.new_page()
                        page.set_default_timeout(15000)
                        page.on("pageerror", lambda error: errors.append(str(error)))
                        page.goto(member_url + "/#approvals")
                        page.get_by_label("Access token").fill(token)
                        page.get_by_role("button", name="Sign in").click()
                        expect(
                            page.get_by_role("heading", name="Approvals", exact=True)
                        ).to_be_visible()
                        return context, page

                    owner_context = browser.new_context(
                        viewport={"width": 1440, "height": 1000}
                    )
                    owner = owner_context.new_page()
                    owner.set_default_timeout(15000)
                    owner.on("pageerror", lambda error: errors.append(str(error)))
                    owner.goto(owner_url + "/#approvals")
                    expect(
                        owner.get_by_role("heading", name="Approvals", exact=True)
                    ).to_be_visible()
                    owner.get_by_label("Filter current page").fill(trial["id"][:8])
                    expect(
                        owner.get_by_role(
                            "article", name="Benchmark trial " + trial["id"]
                        )
                    ).to_be_visible()
                    expect(
                        owner.get_by_role(
                            "article", name="Adapter " + bob_adapter["id"]
                        )
                    ).to_have_count(0)
                    owner.get_by_label("Filter current page").clear()
                    owner.get_by_label("Output type").select_option("benchmark")
                    expect(
                        owner.get_by_role(
                            "article", name="Benchmark trial " + trial["id"]
                        )
                    ).to_be_visible()
                    expect(
                        owner.get_by_role(
                            "article", name="Adapter " + bob_adapter["id"]
                        )
                    ).to_have_count(0)
                    owner.get_by_label("Output type").select_option("")
                    alice_context, alice_page = open_member(alice_token)
                    bob_context, bob_page = open_member(bob_token)

                    alice_item = alice_page.get_by_role(
                        "article", name="Adapter " + alice_adapter["id"]
                    )
                    trial_item = alice_page.get_by_role(
                        "article", name="Benchmark trial " + trial["id"]
                    )
                    bob_item = bob_page.get_by_role(
                        "article", name="Adapter " + bob_adapter["id"]
                    )
                    expect(alice_item).to_be_visible()
                    expect(trial_item).to_be_visible()
                    expect(bob_item).to_be_visible()
                    expect(
                        alice_page.get_by_role(
                            "article", name="Adapter " + bob_adapter["id"]
                        )
                    ).to_have_count(0)
                    expect(
                        bob_page.get_by_role(
                            "article", name="Adapter " + alice_adapter["id"]
                        )
                    ).to_have_count(0)
                    expect(
                        alice_page.get_by_text("My submissions", exact=False)
                    ).to_be_visible()
                    expect(
                        alice_page.get_by_role("button", name="Approve selected")
                    ).to_have_count(0)
                    alice_item.get_by_role("button", name="Inspect").click()
                    detail = alice_page.locator("#approval-detail")
                    expect(detail).to_contain_text(alice_adapter["id"])
                    expect(detail).to_contain_text("Alice")
                    expect(detail).to_contain_text(alice["id"])
                    detail.get_by_text("Input lineage").click()
                    expect(detail).to_contain_text("fixture-base")
                    detail.get_by_text("Evidence", exact=True).click()
                    expect(detail).to_contain_text("adapter_config.json")
                    expect(
                        detail.get_by_role("button", name="Approve", exact=True)
                    ).to_have_count(0)

                    forbidden_lookup = alice_page.request.post(
                        member_url + "/api/approval_get",
                        data={"kind": "adapter", "output_id": bob_adapter["id"]},
                    )
                    assert forbidden_lookup.status in (400, 403, 404), (
                        forbidden_lookup.text()
                    )
                    forbidden_decision = alice_page.request.post(
                        member_url + "/api/approval_decide",
                        data={
                            "items": [
                                {"kind": "adapter", "output_id": alice_adapter["id"]}
                            ],
                            "decision": "approved",
                        },
                    )
                    assert forbidden_decision.status == 403, forbidden_decision.text()

                    owner_item = owner.get_by_role(
                        "article", name="Adapter " + alice_adapter["id"]
                    )
                    expect(owner_item).to_be_visible()
                    owner_item.get_by_role("button", name="Inspect").click()
                    screenshot_dir = os.getenv("LORAFACTORY_SCREENSHOTS")
                    if screenshot_dir:
                        Path(screenshot_dir).mkdir(parents=True, exist_ok=True)
                        owner.screenshot(
                            path=str(Path(screenshot_dir) / "approvals-admin.png"),
                            full_page=True,
                        )
                        alice_page.screenshot(
                            path=str(Path(screenshot_dir) / "approvals-member.png"),
                            full_page=True,
                        )
                    owner.locator("#approval-detail").get_by_role(
                        "button", name="Reject", exact=True
                    ).click()
                    review = owner.locator("#approval-confirm")
                    expect(review).to_contain_text(alice_adapter["id"])
                    reject = review.get_by_role("button", name="Confirm rejection")
                    expect(reject).to_be_disabled()
                    review.get_by_label("Reason").fill("Fixture needs another review")
                    reject.click()
                    expect(owner.get_by_role("status")).to_contain_text("rejected")
                    expect(owner_item).to_have_count(0)

                    owner.get_by_label("Select visible pending").check()
                    owner.get_by_role("button", name="Approve selected").click()
                    bulk = owner.locator("#approval-confirm")
                    expect(bulk).to_contain_text(trial["id"])
                    expect(bulk).to_contain_text(bob_adapter["id"])
                    expect(bulk).to_contain_text(other_trial["id"])
                    competing = owner.request.post(
                        owner_url + "/api/approval_decide",
                        data={
                            "items": [
                                {"kind": "benchmark", "output_id": other_trial["id"]}
                            ],
                            "decision": "approved",
                        },
                    )
                    assert competing.ok, competing.text()
                    bulk.get_by_role("button", name="Confirm approval").click()
                    expect(owner.get_by_role("alert")).to_contain_text(
                        "already been reviewed"
                    )
                    pending = owner.request.post(
                        owner_url + "/api/approval_list",
                        data={"status": "pending"},
                    ).json()
                    assert {row["output_id"] for row in pending["items"]} == {
                        trial["id"],
                        bob_adapter["id"],
                    }
                    bulk.get_by_role("button", name="Cancel").click()
                    owner.get_by_role(
                        "button", name="Refresh", exact=False
                    ).last.click()
                    expect(
                        owner.get_by_role(
                            "article", name="Benchmark trial " + other_trial["id"]
                        )
                    ).to_have_count(0)
                    owner.get_by_label("Select visible pending").check()
                    owner.get_by_role("button", name="Approve selected").click()
                    bulk = owner.locator("#approval-confirm")
                    expect(bulk).to_contain_text(trial["id"])
                    expect(bulk).to_contain_text(bob_adapter["id"])
                    if screenshot_dir:
                        owner.screenshot(
                            path=str(Path(screenshot_dir) / "approvals-bulk.png"),
                            full_page=True,
                        )
                    bulk.get_by_role("button", name="Confirm approval").click()
                    expect(owner.get_by_role("status")).to_contain_text(
                        "2 submissions approved"
                    )
                    expect(owner.get_by_text("No pending submissions")).to_be_visible()
                    owner.get_by_role("tab", name="Approved", exact=False).click()
                    expect(
                        owner.get_by_role(
                            "article", name="Benchmark trial " + trial["id"]
                        )
                    ).to_be_visible()
                    expect(
                        owner.get_by_role(
                            "article", name="Adapter " + bob_adapter["id"]
                        )
                    ).to_be_visible()
                    owner.get_by_role("tab", name="Rejected", exact=False).click()
                    rejected_item = owner.get_by_role(
                        "article", name="Adapter " + alice_adapter["id"]
                    )
                    expect(rejected_item).to_contain_text(
                        "Fixture needs another review"
                    )
                    rejected_item.get_by_role("button", name="Inspect").click()
                    rejected_detail = owner.locator("#approval-detail")
                    rejected_detail.get_by_text("Decision history").click()
                    expect(rejected_detail).to_contain_text(
                        "Fixture needs another review"
                    )

                    alice_page.get_by_role(
                        "button", name="Refresh", exact=False
                    ).last.click()
                    alice_page.get_by_role("tab", name="Rejected", exact=False).click()
                    expect(
                        alice_page.get_by_role(
                            "article", name="Adapter " + alice_adapter["id"]
                        )
                    ).to_contain_text("Fixture needs another review")
                    expect(
                        alice_page.get_by_role(
                            "article", name="Adapter " + bob_adapter["id"]
                        )
                    ).to_have_count(0)
                    bob_page.get_by_role(
                        "button", name="Refresh", exact=False
                    ).last.click()
                    bob_page.get_by_role("tab", name="Approved", exact=False).click()
                    expect(
                        bob_page.get_by_role(
                            "article", name="Adapter " + bob_adapter["id"]
                        )
                    ).to_be_visible()
                    expect(
                        bob_page.get_by_role(
                            "article", name="Benchmark trial " + trial["id"]
                        )
                    ).to_have_count(0)

                    owner.set_viewport_size({"width": 768, "height": 900})
                    assert owner.evaluate(
                        "document.documentElement.scrollWidth <= window.innerWidth"
                    )
                    owner.set_viewport_size({"width": 390, "height": 844})
                    assert owner.evaluate(
                        "document.documentElement.scrollWidth <= window.innerWidth"
                    )
                    assert not errors, errors
                    alice_context.close()
                    bob_context.close()
                    owner_context.close()
                    browser.close()
                print(
                    "Real owner and two member sessions, private evidence and individual/bulk decisions passed."
                )
            except Exception:
                server_log.flush()
                server_log.seek(0)
                print("Server log tail:", server_log.read()[-4000:], file=sys.stderr)
                raise
            finally:
                stop_child(process)


if __name__ == "__main__":
    main()
