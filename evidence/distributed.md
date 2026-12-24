# Distributed execution, access and review verification · 24 December 2026

LoRAFactory 0.5.0 was exercised on one Mac with an Apple M1 Max, 64 GiB unified memory, macOS 27.3 arm64, Python 3.12.13 and Playwright 1.63.0. All ML fixtures used generated weights and small local examples. The [recorded measurements](distributed.json) contain the real accelerator probe, training settings and effects, worker inference counts and package hashes.

The ML-enabled suite passed all 381 tests. The lightweight suite passed 364 tests and skipped five ML cases. Other ML-only modules are collected only with the ML option. Warnings covered the Starlette test transport and PEFT's GPT-2 layer orientation adjustment. No test failures remained.

## What ran

| Exercise | Evidence and outcome |
|---|---|
| Separate release installations | [Package check](../scripts/check_releases.py) created independent environments, started the installed server and connected the installed worker. The worker reported hardware, completed a probe, installed an offline scorer and returned a score. The client environment had no FastAPI, Uvicorn, APScheduler or MCP package. A second installation enabled ML on the worker only. The server dispatched one CPU training step through the dedicated worker listener. It received a checkpoint and an adapter that appeared only in review. Both wheel checksums matched and the 1,034 server and 55 worker package files matched the checkout byte for byte. |
| Three live listeners | [Enrolment check](../tests/check_worker_enrollment.py) started an owner on loopback HTTP plus distinct account and worker HTTPS listeners with a disposable certificate. A separate client used its own CA configuration, requested a code, displayed the configured HTTPS portal address with the Users link, enrolled and reported inventory. The user portal required its own credential. Account and worker revocation took effect. |
| Account boundaries | [Account transport](../tests/test_account_transport.py) and [authority tests](../tests/test_authorization.py) used the FastAPI test transport, two user accounts, enrolled devices and the actual command services. They covered ownership, disabled accounts, read and control boundaries, explicit and indirect local requests, HTTP and authenticated MCP. |
| Reviewed transfers | [File tests](../tests/test_worker_files.py), [worker tests](../tests/test_worker_operations.py) and [dispatch tests](../tests/test_distributed.py) checked pinned snapshots, manifests, ranges, retries, immutable destinations, cancellation, loss of authority, late results, checkpoint uploads, record deduplication and failure handling with isolated workspaces. Device inventory tests also used simulated platform reports. |
| Signed-in browser workflow | [Member workflow](../tests/browser_member_check.py) started separate server and worker processes. A regular user signed in through Chromium, selected their registered host, reviewed the transfers and launched real CPU training. The UI offered neither Local nor Bulk jobs. After administrator review of that job's exact adapter, the user ran an activation probe, previewed and froze the comparison and submitted two trials. The comparison stayed empty while waiting for review. After release the report had one matched pair. The test uses the central service for administrator decisions. |
| Real remote-API execution | [Direct SFT and comparison](../tests/test_distributed_ml.py) used two separate SQLite workspaces connected by in-process HTTP. A regular user trained a tiny GPT-2 on the assigned worker. The centre verified the adapter and checkpoints. The worker held the requested kit preparation until the exact adapter was released, then trained the discriminator. Separate transfer previews kept unrelated benchmark cases out of Direct SFT and kit preparation. Another user could not dispatch, read its job or inspect its candidate. The submitting user could inspect but could not approve. A reviewed probe, frozen experiment and two released trials produced one matched pair. The registered contributor received one training and two benchmarking credits. |
| Remote transfer methods | [Cross-LoRA and Trans-LoRA tests](../tests/test_distributed_transfer.py) ran actual CPU projection and target fitting over the same in-process worker protocol. The test used tiny generated models and deliberately permissive teacher settings for Trans-LoRA. Projection supplied no training checkpoint. |
| Administrator decisions | [Service tests](../tests/test_approvals.py) verified isolation before release, rejection history, stale selection rollback, provenance, concurrent decisions and existing content. Interleaving a write between visibility filtering and the read of assets or trials did not expose the new candidate. Reviewer decisions still resolved the original successful child during a batch retry. [Chromium](../tests/browser_approvals_check.py) used an owner and two account sessions, seeded candidates, real API calls and individual and bulk decisions. The [fixture helper](../scripts/_fixture_approvals.py) checks the exact output set, private evidence and hidden ordinary lookups before approving disposable test outputs. It is absent from application code. |
| Bulk jobs | [Campaign tests](../tests/test_campaigns.py) used controlled connector responses for pure review, independent and combined rows, budgets, duplicate and stale submissions, restart, cancellation and job recovery. Identical retries returned the original campaign after an input changed. Losing administrator access blocked the next stage and prevented queued work from starting. The scheduler wrote one checkpoint for two advancing entries and none while waiting. [Browser checks](../tests/browser_campaigns_check.py) exercised entry, selection, review, progress and cancellation with simulated responses. |
| Real server campaign | [CPU campaign tests](../tests/test_campaign_ml.py) used actual training and inference. A single accepted branch consumed four jobs. A second run trained two specialists on one base, approved one adapter and rejected the other. Only the approved branch ran its probe and two trials, for five total jobs. Both measured results waited for approval. The released comparison contained two observations and one pair. The tests reopened SQLite state between ticks and resubmitted the reviewed request without duplicating the campaign. |
| Workloads | [Version tests](../tests/test_workloads.py) and [browser checks](../tests/browser_workloads_check.py) covered editing, provenance, stale changes, history, archive, restore and JSON exchange. An existing frozen experiment retained its workload after edits. |
| UI and transport | Offline browser assets, navigation, inventory, user administration, real worker selection and runtime review passed. Engine deployment controls also ran against simulated responses. [Transport check](../scripts/check_transport.py) used authenticated stdio MCP and real HTTP against one queue. |
| Local regression workflows | Three CPU production methods yielded 12 reviewed trials and nine pairs. The [comparison browser check](../tests/browser_comparison_check.py) used a six-trial paired benchmark. The web preview matched MCP and the saved chart reopened after restart. Separate checks covered checkpoint recovery, transfer kit reuse, performance mode and the agent harness. |

## Physical Apple Silicon results

The consistency review repeated the browser job below using the existing disposable Unsloth installation. Chromium and MCP produced the same plan and the trained adapter matched the native checkpoint. The remaining accelerator and engine results are from the earlier 0.5.0 run on this machine.

A fresh [Unsloth hardware check](../TRAINER-CHECK.md) selected the MLX recipe with Unsloth 2026.12.14. The synthetic Llama had two layers and hidden size 128. Independent PEFT verification matched the native checkpoint. The maximum absolute logit difference between each adapter and its base measures a change in output. It does not establish training quality.

| Run | Selected step | Maximum absolute logit difference |
|---|---:|---:|
| Initial trainer probe | 1 | 0.0333252 |
| Direct SFT, FP16 LoRA | 3 | 0.0223389 |
| Direct SFT, 4-bit LoRA | 3 | 0.0213623 |
| Restart from base | 3 | 0.0223389 |
| Trans-LoRA | 2 | 0.0091553 |
| Browser-submitted job with matching MCP preview | 1 | 0.0076904 |

The [worker inference check](../scripts/check_worker_engine.py) used a lightweight centre and a separate worker process on loopback. The worker hosted llama.cpp b13678 and vLLM v0.35.0 with Metal in separate runs. For **each** engine, seven assignments through evaluation produced a successful activation probe, two reviewed three-token trials and one matched pair. The script stopped and removed the test profile afterwards. See [engine setup and fixture provenance](engines.md). The packaged client scoring check and source-based Metal runs used different environments.

## Reproduction

Use a fresh checkout environment with uv. Follow [the build matrix](../.github/workflows/verify.yml) for the full portable sequence. Run browser commands with the matching Playwright Chromium installed. The enrolment check creates a temporary TLS certificate automatically.

```sh
uv run --locked python -m pytest -q --tb=short
uv run --locked python tests/check_worker_enrollment.py
uv run --locked python scripts/check_transport.py
uv run --locked python tests/browser_users_check.py
uv run --locked python tests/browser_fleet_check.py
uv run --locked python tests/browser_execution_check.py
uv run --locked python tests/browser_workloads_check.py
uv run --locked python tests/browser_approvals_check.py
uv run --locked python tests/browser_campaigns_check.py
uv run --locked --extra ml python -m pytest --with-ml -q --tb=short
uv run --locked --extra ml python tests/browser_member_check.py
uv run --locked --extra ml python scripts/check_three_methods.py .local/new-three-methods
uv run --locked --extra ml python scripts/build_releases.py --out-dir dist/releases
uv run --locked --extra ml python scripts/check_releases.py dist/releases --offline
uv run --locked --extra ml python scripts/check_releases.py dist/releases --offline --with-worker-ml
```

For a supported accelerator, use the same portable trainer procedure with a new scratch path. Set a specific device when required. The following run used automatic selection on a single eligible device.

```sh
uv run --locked --extra ml python scripts/check_unsloth.py .local/new-trainer --device auto --trans --restart
uv run --locked --extra ml python tests/browser_unsloth_check.py .local/new-trainer --device auto
```

To repeat worker inference, supply the disposable worker data directory containing a verified engine installation, its ID, compatible fixture paths and the central Python executable. The optional template is the reviewed host-specific command from [engine verification](engines.md).

```sh
uv run --locked --extra ml python scripts/check_worker_engine.py WORKER_DATA INSTALLATION_ID MODEL_PATH ADAPTER_PATH --server-python CENTRE_PYTHON
```

## Limits

The centre and worker processes shared one physical host. Full multi-machine, Linux, Windows and CUDA verification for 0.5.0 remains open. [Earlier Linux NVIDIA evidence](unsloth-cuda-linux.md) applies to the trainer. The CI matrix defines work for each host. Only the locally run checks are reported here. No repository, package registry, model or external benchmark was published.
