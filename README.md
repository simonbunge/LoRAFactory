# LoRAFactory

A local workspace for training, transferring and evaluating LoRA adapters. Unsloth is the default trainer. LoRA and 4-bit LoRA have been verified with a tiny local Llama on Apple Silicon and [Linux with an NVIDIA RTX PRO 2000 Blackwell](evidence/unsloth-cuda-linux.md). The Windows CUDA recipe resolves; physical Windows verification is pending. See [support and gaps](SUPPORT.md) before using other models or hardware.

## Start

Run this from the project root with uv installed. The project selects Python 3.12.

```sh
uv run --locked --extra ml lorafactory --data-dir .local/workspace --port 8790
```

Open [LoRAFactory](http://127.0.0.1:8790). The first sync requires access to the package registry or a populated uv cache. Once the dependencies are cached, use the offline command below.

```sh
uv run --offline --locked --extra ml lorafactory --data-dir .local/workspace --port 8790
```

The owner UI is for a trusted single-user machine. It listens on loopback. Anyone with local HTTP access can open an owner session. Keep it private. Ctrl+C stops the process. Start only one owner per data directory. The optional `--isolated` flag creates and prints a new temporary directory. Without either option the default is `~/.lorafactory`. The lighter `uv run lorafactory` is suitable for catalogue and saved results. Use a separate environment for the lightweight install to avoid removing ML dependencies from a running workspace.

## Train with Unsloth

1. Open **Runtimes** and choose the Unsloth recipe for the local accelerator. On a new workspace choose **Review**, inspect the pinned recipe, then install. The first install needs access to PyPI and, for Windows CUDA, the PyTorch wheel directories, or a populated cache. It creates a separate uv environment and trains one step on a temporary random model. It checks the exported adapter on CPU and discards the fixture. Allow time for initial kernel compilation. The main application still needs its `ml` extra. After upgrading from 0.2.0, choose **Probe** to verify an existing installation against the updated launcher.
2. Use a trusted floating-point model directory with a tokenizer and safetensors. Choose **Factory → Direct SFT**, the target, mix or specialist, Unsloth, device and verified installation. Choose **4-bit** for in-memory base quantisation or leave it off. Review the length limit, target modules, validation and save interval. Preview, then launch eligible jobs.
3. Follow **Jobs** for progress, validation, checkpoint choices and failures. The selected PEFT adapter appears in **Library** after an independent reload and an effect check against the original base. Use the same trainer controls for Trans-LoRA after preparing a kit. Cross-LoRA uses projection.

See [trainer settings and rationale](LoRAFactory.md#137-unsloth-trainer-implementation--23-december-2026), [Factory operations](FACTORY.md) and [real Mac verification](evidence/unsloth.md). Only local training is implemented. An existing installation can be probed again after a connector update. A dependency pin change requires a fresh install.

## First comparison

1. Put a trusted local causal model with tokenizer and safetensors weights, a PEFT adapter and a JSONL training file in separate paths under the imports folder shown in Settings. Library → Import asset previews an absolute path. Confirm each pinned snapshot. A linked copy stays at its original location. Jobs shows capture, verification and failures.
2. To train a new adapter, start with rows like `{"prompt":"question one","completion":"yes"}`. In Factory inspect the fields, prepare the slice, inspect the loss mask, create a weighted mix and save a specialist. Choose Direct SFT and one or more targets. Review the resolved modules, settings and exclusions. For the small GPT-2 regression fixture explicitly select the CPU reference trainer and `c_attn`. Submit and open Jobs. [Factory details](FACTORY.md) cover the two transfer workflows.
3. In Library inspect the adapter. Bind an imported adapter to the correct base if needed, then run its activation probe for the selected engine. Review the probe job before launching a comparison.
4. In Workloads create held-out cases with stable IDs. A minimal case list is `[{"id":"held-1","prompt":"test","expected":"yes","max_new_tokens":1}]`. Keep evaluation prompts separate from training. In Experiments choose the base, adapter, engine and workload. Preview, review exclusions, freeze, then launch. The unadapted target is the control. Monitor or pause dispatch in Experiments.
5. In Results choose the experiment, pin a baseline, filter and group observations in Perspective and calculate server analysis. Inspect paired deltas, unmatched rows, retained outputs and score passes. Save the layout to reopen it later. CSV exports contain trial facts. Raw outputs require an explicit request in JSON export.
6. Discover, Hub acquisition, agent assistance and Publish are optional. See [catalogue operations](CATALOG.md). All credentials are environment references, for example `LF_CREDENTIAL_HUB`. Never enter a secret value in a form. Review every file, base, licence and destination before using Publish. Publication requires a separate explicit action and an existing repository.

## Run the miniature workflow

Use a new path for every run. This CPU reference workflow generates tiny random weights locally, runs all three methods and creates a separate inspectable workspace. It requires no accounts, downloads of model weights or provider calls.

```sh
uv run --locked --extra ml python scripts/check_three_methods.py .local/my-fixture
uv run --locked --extra ml lorafactory --data-dir .local/my-fixture/data --port 8791
```

Open Results at [port 8791](http://127.0.0.1:8791). This experiment checks execution and matching. The permissive discriminator threshold and truncated teacher outputs are explicit fixture choices. Do not draw conclusions about task quality from its scores.

## MCP and workers

MCP requires a bearer token. Set `LORAFACTORY_MCP_TOKEN` in the server environment and supply the same secret to the client. Set `LORAFACTORY_MCP_SCOPES` to a comma-separated subset of `read,write,run,admin,delete,publish`. The default is read. Read access can include private workspace records. Restrict it to trusted clients. The endpoint is `http://127.0.0.1:8790/mcp`. The optional `lorafactory-mcp --port 8790` stdio command forwards JSON-RPC to the running owner. It starts no server. [Interface guide](CONTRACT.md) maps actions to screens and tests.

Remote workers use separate secrets. Configure the server's `LORAFACTORY_WORKERS` as a JSON object mapping worker names to unique random tokens. Give each worker only its own `LORAFACTORY_WORKER_TOKEN`. Use a private loopback tunnel for an additional machine. Start a worker with a separate data directory.

```sh
uv run --locked --extra ml lorafactory-worker second --url http://127.0.0.1:8790 --data-dir .local/worker-two
```

Inspect workers in Runtimes. The remote protocol currently supports hardware probes and reviewed deterministic scoring. It displays the cases, references and outputs that would leave the host. Training and inference remain local. The worker data directory must be distinct from the owner directory.

Optional profiles use OpenAI-compatible providers with model enumeration and JSON chat responses. A profile specifies its exact model, role, endpoint, credential reference, request cap and timeout. Saving probes the model listing. Enabling a paid profile can incur provider fees. Limits count calls, including failed attempts. There is no automatic fallback. Keep all profiles disabled for the offline workflow.

## Recovery and retention

A lost attempt becomes failed. Review the logs before retrying frozen inputs. Resuming a paused transfer with an unchanged budget reuses verified stages and can pause again. Change the budget through a new preview. For Unsloth MLX, Jobs offers warm start and restart. The CUDA connector supports restart only. Exact recovery is restricted to compatible earlier checkpoints from the CPU reference trainer with final-step selection. Warm start loads only the delta. Restart starts from the target base. Lowest-validation-loss selection requires a validation split. Recovery options follow the verified trainer's capabilities.

Library eviction keeps provenance. Settings previews cleanup of terminal-job logs. A backup includes managed outputs, private data, logs, local imports and SQLite. Keep backups private and preserve linked originals separately. Stop the owner first. Use a **new** backup path outside the workspace. Restore only a trusted backup at the original path after moving the current directory aside.

```sh
uv run --locked --extra ml lorafactory --data-dir .local/workspace --backup .local/snapshot-01
uv run --locked --extra ml lorafactory --data-dir .local/workspace --restore .local/snapshot-01
```

The second command refuses to overwrite an existing workspace. Restore checks file hashes, rechecks replicas and reconciles interrupted jobs. An isolated environment provides dependency separation only. Use trusted local model files and software. The built-in harness accesses read-only fixture files and cannot execute generated shell commands.

## Verification

Use the [agent instructions](TRAINER-CHECK.md) for a hardware test with a fresh workspace. The same command runs on each supported accelerator.

```sh
uv run --locked --extra ml python scripts/check_unsloth.py .local/trainer-check --device auto
```

Auto selects the only compatible host recipe and verifies it with real training. Require a specific device with `--device cuda` or `--device mlx`. The test stops on a mismatch. Add `--trans` for target fitting and `--restart` for recovery. Use `--warm-start` instead of restart if the trainer supports it. The optional `tests/browser_unsloth_check.py` takes the same workspace and follows the verified device. The report is in `.local/trainer-check/unsloth-evidence.json`.

Run the independent regression checks separately.

```sh
uv run --locked python -m pytest -q
uv run --locked --extra ml python -m pytest --with-ml -q
uv run --locked --extra ml python scripts/check_recovery.py
uv build --wheel
```

The [verification workflow](.github/workflows/verify.yml) runs both suites, the browser, HTTP and MCP checks, and wheel packaging on Linux, macOS and Windows. The full suite adds real CPU model tests. Accelerator results require a separate hardware run. [Acceptance](ACCEPTANCE.md) tracks scenario evidence. [Browser checks](evidence/browser-assets.md) cover installed assets offline. [Benchmark checks](evidence/benchmark.md) distinguish deterministic, simulated and model-backed results. See [release verification](evidence/release.md) for the exact tested commands.
