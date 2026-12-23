# Unsloth release verification · 23 December 2026

LoRAFactory 0.2.1 was built and exercised on macOS 27.3 arm64, Python 3.12.13 and an Apple M1 Max. All example jobs and browser submissions ran in separate disposable workspaces. No model weights, provider accounts, private datasets or user model caches were needed.

## Recorded outcomes

The [automatic selection test](unsloth-auto.json) used a fresh isolated trainer. The [installed-wheel test](unsloth-mlx.json) required the MLX device and re-probed its existing installation. Both generated a random two-layer Llama with hidden size 128, vocabulary 128, four attention heads and FP16 weights. Nine examples were available to the training mix and three were reserved for validation. The mix requested eight seeded draws. LoRA targeted the query and value projections in both layers at rank 4 and alpha 8. Every selected adapter passed a full tensor check against its native save and a separate CPU load in Transformers 4.57.6 with PEFT 0.18.1.

| Operation | Observed outcome | Maximum absolute change in logits |
|---|---|---:|
| Installation probe | One real update, followed by an independent adapter check | 0.033325 |
| Direct SFT | Three updates, three validation measurements, selected step 3 | 0.022339 |
| 4-bit Direct SFT | Runtime MLX affine quantisation, three updates, selected step 3 | 0.021362 |
| Restart | The installed wheel started a new job from the verified base and selected step 3 | 0.022339 |
| Warm start | Fresh job from step 1, new optimisation trajectory, exact mode rejected | 0.031616 |
| Trans-LoRA | 24 inputs generated, two accepted and labelled, two updates on a second random base | 0.009155 |
| Browser launch | One real update after the submitting browser closed | 0.007690 |

The fresh installation exercised warm start. The installed wheel exercised restart. Both runs rejected exact replay. The adapter verification compared up to three examples using the stored base dtype on CPU. The additional independent reload in the script used a separate prompt and fresh model instances. Neither measurement establishes quality. The Trans-LoRA fixture deliberately lowered the discriminator threshold to 0.00001 and allowed truncated teacher completions. Production settings stay unchanged.

The [browser test record](unsloth-browser.json) shows the identical preview digest returned over the web and authenticated Streamable HTTP MCP. A headless Chromium session submitted a real Factory job, disconnected and left the persistent local queue to finish. The test asserted that the registered PEFT adapter matched the selected checkpoint. The installed wheel also passed offline navigation and the authenticated stdio-to-HTTP bridge check.

[Installed and resolved packages](unsloth-packages.json) separates the measured Apple Silicon installation from the Linux and Windows x86-64 binary package resolutions for Python 3.12. Resolution checks availability and constraints only.

## Reproduction

Use [the shared agent guide](../TRAINER-CHECK.md) in a clean checkout. The following commands reproduce the automatic selection and browser checks on a host with a compatible accelerator. Install the matching Playwright Chromium first if needed. Each attempt records the selected device, backend, stage and status in the scratch directory.

```sh
uv run --locked --extra ml python scripts/check_unsloth.py .local/trainer-check --device auto --trans --restart
uv run --locked --extra ml python tests/browser_unsloth_check.py .local/trainer-check
```

For the warm start result, use a fresh directory and replace `--restart` with `--warm-start` on a trainer advertising that capability. Both scripts also accept an explicit `--device`. The hardware test stops on an incompatible host. The browser check verifies that the existing training evidence, frozen job and selected installation agree before submitting a new job.

## Remaining hardware verification

Run the same test on an x86-64 Linux or Windows machine with a physical NVIDIA GPU, targeting the assigned visible device. Record the host, driver, actual device, package versions, FP16 and 4-bit losses, checkpoint selection and reload measurements. Repeat on the other operating system before claiming both environments work on hardware.

```sh
uv run --locked --extra ml python scripts/check_unsloth.py .local/trainer-check --device cuda --trans --restart
```

Neither CPU-only CI nor connector tests using doubles count as CUDA training. No compatible NVIDIA device was present on the verification machine.
