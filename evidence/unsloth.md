# Unsloth release verification · 23 December 2026

LoRAFactory 0.2.0 was built and exercised on macOS 27.3 arm64, Python 3.12.13 and an Apple M1 Max. The main workspace has a verified MLX installation. All example jobs and browser submissions ran in separate disposable workspaces. No model weights, provider accounts, private datasets or user model caches were needed.

## Recorded outcomes

The [installed-wheel test](unsloth-mlx.json) generated a random two-layer Llama with hidden size 128, vocabulary 128, four attention heads and FP16 weights. Nine examples were available to the training mix and three were reserved for validation. The mix requested eight seeded draws. LoRA targeted the query and value projections in both layers at rank 4 and alpha 8. Every selected adapter passed a full tensor check against its native save and a separate CPU load in Transformers 4.57.6 with PEFT 0.18.1.

| Operation | Observed outcome | Maximum absolute change in logits |
|---|---|---:|
| Installation probe | One real update, followed by an independent adapter check | 0.033325 |
| Direct SFT | Three updates, three validation measurements, selected step 3 | 0.022339 |
| 4-bit Direct SFT | Runtime MLX affine quantisation, three updates, selected step 3 | 0.021362 |
| Warm start | Fresh job from step 1, new optimisation trajectory, exact mode rejected | 0.031616 |
| Trans-LoRA | 24 inputs generated, two accepted and labelled, two updates on a second random base | 0.009155 |
| Browser launch | One real update after the submitting browser closed | 0.007690 |

The adapter verification compared up to three examples using the stored base dtype on CPU. The additional independent reload in the script used a separate prompt and fresh model instances. Neither measurement establishes quality. The Trans-LoRA fixture deliberately lowered the discriminator threshold to 0.00001 and allowed truncated teacher completions. Production settings stay unchanged.

The [browser test record](unsloth-browser.json) shows the identical preview digest returned over the web and authenticated Streamable HTTP MCP. A headless Chromium session submitted a real Factory job, disconnected and left the persistent local queue to finish. The test asserted that the registered PEFT adapter matched the selected checkpoint. The installed wheel also passed offline navigation and the authenticated stdio-to-HTTP bridge check.

[Installed and resolved packages](unsloth-packages.json) lists the Apple Silicon installation separately from the Linux package resolution. The latter used the Linux x86-64 Python 3.12 target with binary wheels and no builds. It does not establish NVIDIA hardware support.

## Reproduction

Run from the project checkout. The commands below use new directories. A cold setup needs network access to the registry, a working Metal device, and Chromium for the browser checks. If the machine has an existing Playwright browser, set `LORAFACTORY_TEST_CHROMIUM` to its executable path. The trainer tests need a host process with access to Metal. A restricted sandbox here returned `No Metal device available`. PyTorch also required host execution.

```sh
export UV_CACHE_DIR="$PWD/.uv-cache"
uv sync --locked --extra ml
.venv/bin/python -m pytest -q
LF_TEST_ML=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q
uv build --wheel
uv export --locked --extra ml --no-emit-project --no-hashes --output-file .local/wheel-requirements.txt
uv venv --no-project --python .venv/bin/python .local/verify-02
uv pip install --python .local/verify-02/bin/python --constraints .local/wheel-requirements.txt 'dist/lorafactory-0.2.0-py3-none-any.whl[ml]' playwright
cd .local
verify-02/bin/python -I ../scripts/check_unsloth.py new-mlx-check --trans --warm-start
verify-02/bin/python -I ../tests/browser_unsloth_check.py new-mlx-check
verify-02/bin/python -I ../tests/browser_app_check.py
verify-02/bin/python -I ../scripts/check_transport.py
```

Observed 80 fast tests and 92 tests with the ML flag. The full run completed in 37.26 seconds with nine warnings. The checkout also passed Ruff checks for imports, syntax and undefined names. The installed wheel SHA-256 was `3b2414c4f215d46cb474680821b05cd2bdfe216a8d03c1f72a8ef29cfa8c4cb8`.

The CPU regression scripts still exercise the explicit reference connector. Running `check_three_methods.py` and `check_trans_reuse.py` consecutively in a fresh shared scratch directory yielded 12 trials, nine matched pairs and a second transfer after removal of the synthetic examples. `check_recovery.py` matched the original losses and adapter weights exactly after recovery from step 2. It also interrupted a separate CPU job after step 5 and recovered through step 100.

## Remaining hardware verification

On a Linux x86-64 machine with an NVIDIA GPU, launch `uv run --locked --extra ml lorafactory --data-dir .local/cuda-check` from the checkout. In Runtimes review and install `unsloth-cuda`. The installation runs a real one-step LoRA probe. Verify the recorded CUDA device and changed logits. Use Factory to run the same pinned floating model with 4-bit loading and a validation split, then independently load the exported PEFT adapter on the original base. Record the device, versions, selected checkpoint and numerical evidence before marking CUDA training or cross-machine portability verified.
