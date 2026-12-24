# Agent task — Verify LoRAFactory training

Run this task on the machine with the accelerator. Use a terminal in the designated [LoRAFactory](https://github.com/simonbunge/LoRAFactory) checkout or the extracted source package. Use 0.2.1 or later. Leave tracked files and dependency pins unchanged. Return the results to the requester without publishing them.

## 1. Identify the target

Record the revision with `git rev-parse HEAD` if available, the package version in `pyproject.toml`, OS, architecture and `uv --version`. Check that this session can access the intended GPU. On an NVIDIA host record the GPU and driver using `nvidia-smi --query-gpu=index,name,driver_version,memory.total --format=csv`. On Apple Silicon record the chip and macOS version. Use the assigned GPU visibility settings. The CUDA connector selects the first visible GPU.

If the session lacks the requested hardware, report **BLOCKED** with the missing prerequisite. Do not switch devices, change drivers or rent another host. Use a fresh scratch directory and allow registry access for the initial application and trainer installs. The model and data are generated locally.

## 2. Run the shared check

Run one command from the project root. When a specific accelerator was requested, replace `auto` with the required device, such as `cuda` or `mlx`. For a CUDA assignment always require `--device cuda`. Auto selects the sole recipe compatible with the host OS and architecture. Only a real one-step training probe verifies the hardware.

```sh
uv run --locked --extra ml python scripts/check_unsloth.py .local/trainer-check --device auto
```

The test uses the local job queue directly. Leave the web server stopped for this scratch directory. It generates a floating-point Llama with two layers, nine training rows and three validation rows. It runs three steps of FP16 LoRA and three of 4-bit QLoRA, saves every step, selects the lowest validation loss and independently loads each registered PEFT adapter against the original base.

In the 0.5.0 verification scripts, the test checks that new candidates stay private and approves only the exact outputs produced by the disposable fixture. Never run it in a live workspace.

For wider coverage add `--trans` for Trans-LoRA and `--restart` for recovery from the pinned base. To test adapter warm start on a capable trainer use `--warm-start` in place of `--restart`. An unsupported request must stop with a reason. Do not change a requested mode to obtain a pass.

When browser verification is requested and Playwright Chromium is available, run the following on the same successful workspace. It uses the recorded device and installation, compares the browser and authenticated MCP plans and checks a real one-step job after the browser closes.

```sh
uv run --locked --extra ml python tests/browser_unsloth_check.py .local/trainer-check
```

## 3. Report the result

Read `.local/trainer-check/unsloth-evidence.json` from this run. Report **PASS**, **FAIL** or **BLOCKED**. Give the revision, hardware, Python and trainer versions, requested and actual backend, one-step probe delta, and this table. Label omitted stages **NOT RUN**.

| Mode | Status | Losses | Validation losses | Selected step | Native checkpoint match | PEFT logit delta | Independent reload delta |
|---|---|---|---|---|---|---|---|
| FP16 LoRA | | | | | | | |
| 4-bit QLoRA | | | | | | | |

- **PASS** requires exit code zero, `status=succeeded`, the intended GPU in `probe` and both `direct_sft` entries (`none` and `4bit`). Require three finite training and validation losses per mode, the best checkpoint, matching native tensors and finite positive deltas on both reloads. Include separately requested recovery, transfer or browser results. The CPU reload is intentional. This test measures correct execution, not model quality.
- **BLOCKED** means a missing prerequisite prevented the requested test. Identify what is missing and how to retry. Mock tests and CPU reference training cannot verify accelerator support.
- **FAIL** means a requested check ran and failed. Include the first failed stage, job ID, a short redacted error excerpt and any completed results. Inspect `data/training/<job-id>/attempt-1/` under the scratch directory for `trainer.log` and `verification.log`. Transfer attempts use `data/transfers/`. Installation errors are retained in the workspace installation record. Keep raw logs, machine-specific paths and the scratch workspace private.

Do not reuse an older success file after a failed command. Confirm the checkout remains unchanged at the end.
