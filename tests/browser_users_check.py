"""Exercise Users and device enrollment with a real local application and browser."""

import base64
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
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    root = f"http://127.0.0.1:{port}"
    with tempfile.TemporaryDirectory(prefix="lorafactory-users-") as tmp:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "lorafactory.main",
                "--port",
                str(port),
                "--data-dir",
                tmp,
            ],
            cwd=tmp,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            with httpx.Client(base_url=root, trust_env=False, timeout=10) as client:
                for _ in range(120):
                    if process.poll() is not None:
                        raise RuntimeError("Application exited during startup")
                    try:
                        client.get("/").raise_for_status()
                        break
                    except httpx.ConnectError:
                        time.sleep(0.1)
                else:
                    raise TimeoutError("Application did not start")
                device = client.post(
                    "/device/authorize",
                    json={"identity": "test-gpu", "name": "Fixture GPU"},
                ).json()
                with sync_playwright() as pw:
                    browser = pw.chromium.launch(
                        headless=True,
                        executable_path=os.getenv("LORAFACTORY_TEST_CHROMIUM") or None,
                    )
                    page = browser.new_page(viewport={"width": 1280, "height": 900})
                    errors = []
                    page.on("pageerror", lambda error: errors.append(str(error)))
                    page.goto(root + "/#users")
                    expect(
                        page.get_by_role("heading", name="Users", exact=True)
                    ).to_be_visible()
                    page.get_by_label("Display name").fill("Alice")
                    image = Path(tmp) / "profile.png"
                    image.write_bytes(
                        base64.b64decode(
                            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAusB9Wl4P2oAAAAASUVORK5CYII="
                        )
                    )
                    page.get_by_label("Profile picture", exact=False).set_input_files(
                        str(image)
                    )
                    expect(
                        page.get_by_alt_text("Profile picture preview")
                    ).to_be_visible()
                    with page.expect_response("**/api/user_save") as saved:
                        page.get_by_role("button", name="Save user").click()
                    assert saved.value.ok, saved.value.text()
                    expect(page.get_by_text("Alice", exact=True)).to_be_visible()
                    expect(
                        page.get_by_alt_text("Alice profile picture")
                    ).to_be_visible()
                    expect(
                        page.get_by_text("User · Active", exact=False)
                    ).to_be_visible()
                    with page.expect_response("**/api/account_issue") as issued:
                        page.get_by_role("button", name="Issue access").click()
                    assert issued.value.ok, issued.value.text()
                    access = page.get_by_label("Issued access token").input_value()
                    assert (
                        access.startswith("lfu_")
                        and access == issued.value.json()["token"]
                    )
                    page.get_by_role("button", name="Done", exact=True).click()
                    expect(page.get_by_label("Issued access token")).to_have_count(0)
                    page.once("dialog", lambda dialog: dialog.accept())
                    with page.expect_response("**/api/account_revoke") as revoked:
                        page.get_by_role("button", name="Revoke access").click()
                    assert revoked.value.ok, revoked.value.text()
                    with page.expect_response("**/api/user_local_set"):
                        page.get_by_role("button", name="Use locally").click()
                    expect(
                        page.get_by_text("Active · Local contributor")
                    ).to_be_visible()
                    page.get_by_label("Worker code").fill(device["user_code"])
                    page.get_by_role("button", name="Review worker").click()
                    expect(page.get_by_text("Fixture GPU", exact=True)).to_be_visible()
                    page.get_by_label("Contributor", exact=False).select_option(
                        label="Alice"
                    )
                    with page.expect_response("**/api/device_approve") as response:
                        page.get_by_role("button", name="Approve worker").click()
                    assert response.value.ok, response.value.text()
                    token = client.post(
                        "/device/token", json={"device_code": device["device_code"]}
                    ).json()
                    assert token["identity"] == "test-gpu" and token["access_token"]
                    page.locator(".users-page").get_by_role(
                        "button", name="Refresh", exact=False
                    ).click()
                    expect(page.get_by_text("test-gpu", exact=True)).to_be_visible()
                    page.once("dialog", lambda dialog: dialog.accept())
                    page.get_by_role("button", name="Revoke", exact=True).click()
                    expect(page.get_by_text("Alice · Revoked")).to_be_visible()
                    image_dir = os.environ.get("LORAFACTORY_SCREENSHOTS")
                    if image_dir:
                        Path(image_dir).mkdir(parents=True, exist_ok=True)
                        page.screenshot(
                            path=str(Path(image_dir) / "users.png"), full_page=True
                        )
                    assert not errors, errors
                    browser.close()
            print("Users UI created a contributor and approved and revoked a worker.")
        finally:
            stop_child(process)


if __name__ == "__main__":
    main()
