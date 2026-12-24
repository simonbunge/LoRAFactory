# Inference engine verification · 24 December 2026

LoRAFactory 0.3.0 ran on macOS 27.3 arm64, Apple M1 Max, Python 3.12.13. The [measured results](engines.json) include the official release files, checksums, synthetic model and adapter manifest digests, per-trial statuses and token counts. All model weights were generated locally. Output quality and production throughput were outside this check.

## Observed behavior

| Check | Result |
|---|---|
| Release discovery | The owner HTTP API returned 100 releases on page one for each official GitHub repository and indicated more pages. The installed wheel displayed 100 live choices in both Chromium menus. Selecting b13678 and v0.35.0 resolved the expected official files in each review. |
| llama.cpp b13678 | The native Metal server passed its device, model and GGUF LoRA checks. A base-only trial returned three tokens. A separate adapter probe and two measured trials formed one matched pair with three output tokens per trial. |
| llama.cpp CPU profile | A separate b13678 CPU installation ran with `--gpu-layers 0` on the Mac. Its activation probe, two three-token trials and one matched pair passed. Reviewed uninstall removed the CPU directory and all three existing installations still verified. This records the explicit offload setting. No profiler measured individual operations. |
| llama.cpp b5046 | GitHub provided no checksum. The separate hashing job downloaded the archive, then the install matched that local checksum on a second download. Both versions remained installed. The older release passed a base-only trial with three output tokens. |
| vLLM v0.35.0 | The macOS core wheel reported `0.35.0+cpu`. The matching vLLM-Metal plugin selected `MetalPlatform` and MLX detected the GPU. The PEFT activation probe and both measured trials succeeded with three output tokens each and one matched pair. |
| Coexistence | Both servers ran simultaneously on ports 18081 and 18082, each completing separate base and adapter requests. The HTTP previews matched the authenticated MCP previews. MCP started, read logs, stopped and removed the two profiles. No managed process remained. |
| Restart and failure handling | A real llama.cpp restart created a different process and instance, rejected the old binding and served a new control. Tests also cover port collision, altered installations, lease protection, invalid identities, unexpected exits and interrupted owners. |
| Browser and package | A fresh environment installed the 0.3.0 wheel. Chromium saved, launched, inspected, selected for benchmarking and stopped both real engines. Those lifecycle checks used an offline release list. The live menus were checked separately. Packaged UI assets, the Perspective grid and chart, HTTP and the stdio MCP bridge passed. |

The llama.cpp test observed per-request scales of 0 and 1, with different token log probabilities. The vLLM test observed separate `lf-base` and `lf-adapter` completions and a first-token log probability difference of approximately 0.00882. The direct fixture checks exercise the adapter path on these small models. A server acknowledging an alias alone cannot demonstrate the quality of a trained adapter.

## Reproduce against a real release

Use a new disposable workspace. Install through [Engines](../ENGINES.md) and record the installation ID under **Installation details**. Stop the LoRAFactory owner before running the hardware check. It acquires the same workspace lock, creates catalogue copies and benchmark records, and removes its own server profile when complete. It selects a free port unless given `--port`.

Generate a GGUF model and adapter in an isolated environment, then run the same checker with or without the adapter. Substitute the actual installation ID for `LLAMA_ID`.

```sh
uv run --no-project --python 3.12 --with gguf==0.19.0 --with numpy python scripts/engine_fixture.py .local/tiny-gguf
uv run --locked --extra ml python scripts/check_engine.py .local/engine-check LLAMA_ID .local/tiny-gguf/tiny-random-llama.gguf
uv run --locked --extra ml python scripts/check_engine.py .local/engine-check LLAMA_ID .local/tiny-gguf/tiny-random-llama.gguf --adapter .local/tiny-gguf/tiny-random-adapter.gguf
```

Generate a PEFT pair and replace `VLLM_ID` with the vLLM installation ID. The example uses a 64-token context, a single sequence and a 32 MiB KV cache. This keeps the fixture small on shared-memory machines. Preserve the template as one literal argument. The single-quoted form below works in POSIX shells and PowerShell.

```sh
uv run --locked --extra ml python scripts/engine_peft_fixture.py .local/tiny-peft
uv run --locked --extra ml python scripts/check_engine.py .local/engine-check VLLM_ID .local/tiny-peft/model --adapter .local/tiny-peft/adapter --start-timeout 360 --template '${EXECUTABLE} serve ${MODEL} --host ${HOST} --port ${PORT} --served-model-name lf-base --enable-lora --lora-modules lf-adapter=${ADAPTER} --max-model-len 64 --max-num-seqs 1 --kv-cache-memory-bytes 33554432'
```

Run the real browser check with a verified installation and existing bound Library IDs in a disposable workspace. It accepts the same optional `--template` argument. Use the bounded template above when checking the tiny vLLM fixture.

```sh
uv run --locked --extra ml python tests/browser_engine_real_check.py .local/engine-check INSTALLATION_ID MODEL_ID --adapter-id ADAPTER_ID
```

## Regression coverage

The lightweight suite passed 266 tests. The ML-enabled suite passed 278 tests. No tests were skipped. FastAPI's TestClient emitted a dependency deprecation warning. The existing CPU PEFT fixtures also emitted Conv1D configuration warnings.

[Server tests](../tests/test_engine_servers.py) use a local HTTP stand-in to exercise real process supervision, HTTP, MCP and SQLite. [Protocol tests](../tests/test_engine_protocol.py) use mocked HTTP responses to exercise both engines' failure paths. The [portable browser workflow](../tests/browser_engines_check.py) simulates the deployment responses. The [CI matrix](../.github/workflows/verify.yml) includes that workflow and both Python suites. These tests do not establish hardware compatibility.

Physical Windows and Linux inference deployments, Intel macOS, CUDA, Vulkan and vLLM CPU were not run here. The [Linux CUDA training evidence](unsloth-cuda-linux.md) concerns the separate trainer. Versions other than the three listed above can vary in packaging, options, accelerator support and protocol behavior.
