"""Check real app navigation offline in a disposable headless browser.

Run with `uv run --locked --extra ml python tests/browser_app_check.py`. The optional
LORAFACTORY_TEST_CHROMIUM variable selects an existing Chromium executable.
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

from lorafactory.runner import stop_child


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

                def recipes_for(devices):
                    return {
                        "items": [
                            {
                                "id": f"unsloth-{device}",
                                "name": f"Unsloth {device}",
                                "device_label": {
                                    "mlx": "Apple Silicon · MLX",
                                    "cuda": "NVIDIA · CUDA",
                                }[device],
                                "role": "trainer",
                                "device": device,
                                "version": "fixture",
                                "supported": device in devices,
                            }
                            for device in ("mlx", "cuda")
                        ]
                    }

                page.route(
                    "**/api/runtime_recipes",
                    lambda route: route.fulfill(status=200, json=recipes_for({"cuda"})),
                )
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
                    page.locator("nav").get_by_role(
                        "button", name=label, exact=True
                    ).click()
                    assert page.locator("h1").inner_text() == label
                    if label == "Factory":
                        factory_form = page.locator("form").filter(
                            has_text="Preview jobs"
                        )
                        method = factory_form.locator("select").first
                        assert method.input_value() == "direct_sft"
                        trainer = (
                            factory_form.locator("label")
                            .filter(has_text="Changing trainer sets suggested")
                            .locator("select")
                        )
                        device = factory_form.get_by_label(
                            re.compile(r"^Training device")
                        )
                        quantization = factory_form.get_by_label("Base quantization")
                        assert trainer.input_value() == "unsloth"
                        expect(device).to_have_value("cuda")
                        assert (
                            factory_form.get_by_label(
                                "Trainer installation"
                            ).input_value()
                            == ""
                        )
                        assert factory_form.get_by_text(
                            "No installation found for this device"
                        ).is_visible()
                        assert (
                            factory_form.get_by_label("Target modules").input_value()
                            == "q_proj, v_proj"
                        )
                        device.select_option("mlx")
                        assert device.input_value() == "mlx"
                        quantization.select_option("4bit")
                        assert quantization.input_value() == "4bit"
                        trainer.select_option("cpu_reference")
                        assert (
                            factory_form.get_by_label(
                                re.compile(r"^Training device")
                            ).count()
                            == 0
                        )
                        assert (
                            factory_form.get_by_label("Target modules").input_value()
                            == "c_attn"
                        )
                        quantization.select_option("cpu_int8_weight_only")
                        trainer.select_option("unsloth")
                        assert device.input_value() == "mlx"
                        assert quantization.input_value() == "none"
                        requests = []

                        def preview_factory(route, request, requests=requests):
                            payload = request.post_data_json
                            requests.append(payload)
                            preset = payload["preset"]
                            selected = preset.get("installation_id")
                            runtime = (
                                {"id": selected, "versions": {"unsloth": "2026.12.14"}}
                                if selected
                                else None
                            )
                            estimates = {
                                "effective_batch": 2,
                                "steps": 10,
                                "trainable_parameters": 512,
                                "backend": "unsloth-" + preset.get("device", "mlx"),
                                "quantization": "MLX runtime 4-bit affine",
                            }
                            plan = {
                                "method": payload["method"],
                                "digest": "reviewed-plan",
                                "preset": {**preset, "dtype": "float16"},
                                "trainer_runtime": runtime,
                            }
                            if payload["method"] == "trans_lora" and selected:
                                plan["targets"] = [
                                    {
                                        "target": {
                                            "id": "fixture-model",
                                            "digest": "base-digest",
                                        },
                                        "generator": {
                                            "id": "fixture-model",
                                            "digest": "base-digest",
                                        },
                                        "estimates": estimates,
                                    }
                                ]
                            else:
                                reason = "Select a verified Unsloth installation"
                                if payload["method"] == "cross_lora":
                                    reason = "Cross-LoRA unavailable: Select a source base and adapter"
                                plan["rows"] = [
                                    {
                                        "target_id": "fixture-model",
                                        "eligible": bool(selected)
                                        and payload["method"] != "cross_lora",
                                        "reasons": []
                                        if selected
                                        and payload["method"] != "cross_lora"
                                        else [reason],
                                        "estimates": estimates
                                        if payload["method"] != "cross_lora"
                                        else {},
                                    }
                                ]
                            route.fulfill(status=200, json={"plan": plan})

                        page.route("**/api/factory_preview", preview_factory)
                        page.route(
                            "**/api/catalog_list",
                            lambda route: route.fulfill(
                                status=200,
                                json={
                                    "assets": [
                                        {
                                            "id": "fixture-model",
                                            "name": "Fixture",
                                            "kind": "model",
                                        }
                                    ]
                                },
                            ),
                        )
                        page.locator("nav button").filter(has_text="Factory").click()
                        factory_form.get_by_role("option", name="Fixture").wait_for(
                            state="attached"
                        )
                        factory_form.get_by_label("Target models").select_option(
                            "fixture-model"
                        )
                        quantization.select_option("4bit")
                        factory_form.get_by_role("button", name="Preview jobs").click()
                        page.get_by_text(
                            "Select a verified Unsloth installation", exact=True
                        ).wait_for()
                        assert requests[-1]["preset"]["trainer"] == "unsloth"
                        assert requests[-1]["preset"]["device"] == "mlx"
                        assert requests[-1]["preset"]["quantization"] == "4bit"
                        assert requests[-1]["preset"]["target_modules"] == [
                            "q_proj",
                            "v_proj",
                        ]
                        page.get_by_text(
                            "Frozen plan and effective configuration"
                        ).click()
                        assert (
                            page.get_by_text("reviewed-plan", exact=False).count() >= 1
                        )
                        assert page.get_by_role(
                            "button", name="Launch eligible jobs"
                        ).is_disabled()

                        def state_with_installations(route):
                            state = {
                                "cursor": 0,
                                "jobs": [
                                    {
                                        "id": "trans-job",
                                        "action": "trans_run",
                                        "status": "failed",
                                        "payload": {"plan": {"method": "trans_lora"}},
                                    },
                                    {
                                        "id": "direct-job",
                                        "action": "factory_train",
                                        "status": "failed",
                                        "payload": {"plan": {"method": "direct_sft"}},
                                    },
                                ],
                                "workers": [],
                                "records": [
                                    {
                                        "id": "mlx-fixture",
                                        "kind": "installation",
                                        "role": "trainer",
                                        "name": "Unsloth MLX fixture",
                                        "version": "2026.12.14",
                                        "status": "verified",
                                        "recipe": {"device": "mlx"},
                                    },
                                    {
                                        "id": "cuda-fixture",
                                        "kind": "installation",
                                        "role": "trainer",
                                        "name": "Unsloth CUDA fixture",
                                        "version": "2026.12.14",
                                        "status": "verified",
                                        "recipe": {"device": "cuda"},
                                    },
                                    {
                                        "id": "failed-fixture",
                                        "kind": "installation",
                                        "role": "trainer",
                                        "name": "Failed fixture",
                                        "version": "2026.12.14",
                                        "status": "failed",
                                        "recipe": {"device": "mlx"},
                                    },
                                ],
                            }
                            route.fulfill(status=200, json=state)

                        page.route("**/api/state", state_with_installations)
                        page.locator("nav button").filter(has_text="Factory").click()
                        installation = factory_form.get_by_label("Trainer installation")
                        installation.get_by_role(
                            "option", name="Unsloth MLX fixture · 2026.12.14 · verified"
                        ).wait_for(state="attached")
                        failed_option = installation.get_by_role(
                            "option", name="Failed fixture · 2026.12.14 · failed"
                        )
                        expect(failed_option).to_have_js_property("disabled", True)
                        installation.select_option("mlx-fixture")
                        factory_form.get_by_role("button", name="Preview jobs").click()
                        page.get_by_text("Verified installation mlx-fixture").wait_for()
                        assert page.get_by_text(
                            "Unsloth 2026.12.14 · Apple Silicon · MLX · float16 · 4-bit base"
                        ).is_visible()
                        assert page.get_by_text(
                            "Effective batch 2 · 10 steps · 512 trainable parameters",
                            exact=False,
                        ).is_visible()
                        assert page.get_by_text(
                            "Final checkpoint. Validation uses the selected mix",
                            exact=False,
                        ).is_visible()
                        assert page.get_by_role(
                            "button", name="Launch eligible jobs"
                        ).is_enabled()
                        checkpoint_choice = (
                            factory_form.locator("label")
                            .filter(has_text="Lowest validation loss")
                            .locator("select")
                        )
                        checkpoint_choice.select_option("best_validation")
                        assert page.get_by_text("Production plan").count() == 0
                        factory_form.get_by_role("button", name="Preview jobs").click()
                        page.get_by_text(
                            "Lowest validation loss. A validation slice is required.",
                            exact=False,
                        ).wait_for()
                        assert requests[-1]["preset"]["selection"] == "best_validation"
                        device.select_option("cuda")
                        assert page.get_by_text("Production plan").count() == 0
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
                        factory_form.get_by_role("button", name="Preview jobs").click()
                        page.get_by_text(
                            "Cross-LoRA unavailable: Select a source base and adapter",
                            exact=True,
                        ).wait_for()
                        assert page.get_by_text(
                            "A projection has no training checkpoint", exact=False
                        ).is_visible()
                        assert page.get_by_text("Trainer ·", exact=False).count() == 0
                        method.select_option("trans_lora")
                        quantization.select_option("4bit")
                        installation = factory_form.get_by_label("Trainer installation")
                        installation.select_option("cuda-fixture")
                        assert quantization.input_value() == "4bit"
                        assert (
                            factory_form.locator("label")
                            .filter(has_text="Trans-LoRA uses the final checkpoint")
                            .locator("select")
                            .input_value()
                            == "final"
                        )
                        assert (
                            factory_form.locator("label")
                            .filter(has_text="Verified transfer kit")
                            .is_visible()
                        )
                        page.route("**/api/trans_preview", preview_factory)
                        factory_form.get_by_role("button", name="Preview jobs").click()
                        page.get_by_text(
                            "Verified installation cuda-fixture"
                        ).wait_for()
                        assert page.get_by_text(
                            "No validation split. The final checkpoint is selected.",
                            exact=False,
                        ).is_visible()
                        assert page.get_by_text("Generator Fixture").is_visible()
                        assert page.get_by_role(
                            "button", name="Launch eligible jobs"
                        ).is_enabled()
                        assert requests[-1]["preset"]["trainer"] == "unsloth"
                        assert requests[-1]["preset"]["device"] == "cuda"
                        assert requests[-1]["preset"]["quantization"] == "4bit"
                        assert requests[-1]["preset"]["selection"] == "final"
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
                page.locator("nav").get_by_role(
                    "button", name="Jobs", exact=True
                ).click()
                page.route(
                    "**/api/job",
                    lambda route: route.fulfill(status=200, json={"attempts": []}),
                )
                page.route(
                    "**/api/events",
                    lambda route: route.fulfill(status=200, json={"items": []}),
                )

                def fixture_checkpoints(route):
                    job_id = route.request.post_data_json["id"]
                    modes = ["warm_start", "restart"]
                    if job_id == "direct-job":
                        modes.insert(0, "exact")
                    route.fulfill(
                        status=200,
                        json={
                            "items": [
                                {"step": 5, "digest": "fixture-digest", "modes": modes}
                            ]
                        },
                    )

                page.route("**/api/checkpoints", fixture_checkpoints)
                page.locator("tbody tr").filter(has_text="trans_run").click()
                dialog = page.get_by_role("dialog")
                dialog.get_by_text(
                    "Warm start loads adapter weights", exact=False
                ).wait_for()
                assert (
                    dialog.get_by_text(
                        "Exact resume restores optimiser", exact=False
                    ).count()
                    == 0
                )
                assert dialog.get_by_text("Restart begins from the base.").is_visible()
                dialog.get_by_role("button", name="Close").click()
                page.locator("tbody tr").filter(has_text="factory_train").click()
                dialog.get_by_text(
                    "Exact resume restores optimiser", exact=False
                ).wait_for()
                dialog.get_by_role("button", name="Close").click()
                assert not errors, errors
                assert not blocked, blocked
                # Exercise recipe-driven defaults on simulated host capabilities.
                for supported, expected in [
                    ({"mlx"}, "mlx"),
                    (set(), ""),
                    ({"mlx", "cuda"}, ""),
                ]:
                    other = browser.new_page()
                    other.route("**/*", guard)
                    other.route(
                        "**/api/runtime_recipes",
                        lambda route, request, supported=supported: route.fulfill(
                            status=200, json=recipes_for(supported)
                        ),
                    )
                    with other.expect_response("**/api/runtime_recipes"):
                        other.goto(origin + "/#factory")
                    device_choice = other.get_by_label(re.compile(r"^Training device"))
                    device_choice.wait_for()
                    expect(device_choice).to_have_value(expected)
                    if not expected:
                        assert other.get_by_text(
                            "Select a training device to see its installations."
                        ).is_visible()
                    device_choice.select_option("cuda")
                    other.locator("nav button").filter(has_text="Overview").click()
                    other.locator("nav button").filter(has_text="Factory").click()
                    assert device_choice.input_value() == "cuda"
                    other.close()
                browser.close()
            print(
                "Offline application navigation passed without browser errors or external requests"
            )
        finally:
            stop_child(proc)


if __name__ == "__main__":
    main()
