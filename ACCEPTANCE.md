# LoRAFactory · acceptance and handover

The criteria follow specification v1.2 with the [0.5.1 amendment](RETIREMENT.md). Results apply to the configurations recorded below.

## Progress

### Direct SFT and historical adapters · 0.5.1

The [upgrade and verification notes](RETIREMENT.md) cover retirement of Cross-LoRA and Trans-LoRA. A20–A25 and A40 are historical. A26 continues to apply to existing outputs. Earlier progress entries describe their respective versions.

| Case | Scenario | Status | Evidence |
|---|---|---|---|
| A41 | Reject retired operations locally and remotely, cancel stale jobs once and preserve existing results through restore | Passed locally | tests/test_retirement.py, tests/test_campaigns.py and the populated 0.5.0 upgrade rehearsal |
| A42 | Train with Direct SFT, compare with an import and verify isolated execution | Passed on CPU | scripts/check_sft_import.py and scripts/check_isolation.py |

Local regression checks passed with 374 tests and three skips in the lightweight environment and 388 tests with ML installed. The application, execution, approvals, campaigns and member browser checks and MCP transport check passed. The installed 0.5.1 worker returned a score and a private CPU-trained adapter to the installed server on one host.

### Distributed execution, accounts and approvals · 0.5.0

Implemented the [0.4.0 distributed milestone](LoRAFactory.md#139-distributed-execution-and-contributors--24-december-2026) and the [0.5.0 access, approval and batch requirements](LoRAFactory.md#1310-user-access-review-and-bulk-execution--24-december-2026) in one pair of server and worker packages. See [setup and enrolment](DISTRIBUTED.md), [workload curation](WORKLOADS.md), [package installation](RELEASES.md) and [verification evidence](evidence/distributed.md).

- The authenticated portal assigned a registered worker to a regular contributor for training and matched benchmarking. The server refused direct main-node execution, another user's assignments and regular-user release attempts. User and worker HTTPS listeners passed a live local connection and revocation check.
- Local and remote outputs stayed private pending administrator review. The multiple-specialist CPU campaign released one adapter, blocked a rejected sibling, waited for both trial decisions and reported one pair. Reopening the workspace and resubmitting the reviewed plan produced no duplicate jobs.
- The final review passed 381 tests with ML enabled and 364 lightweight tests with five ML cases skipped. The independently installed server and worker completed an offline scoring job. With the worker's ML extra, the lightweight server dispatched CPU training and received a checkpoint and private adapter. A browser-submitted Unsloth step on Apple Silicon matched the MCP plan and native checkpoint. Earlier 0.5.0 checks covered 4-bit training, restart, Trans-LoRA and worker-hosted llama.cpp and vLLM trials.
- The review also verified that a queued campaign cannot start new work after its administrator loses access, an identical retry recovers the original campaign after input changes, and a waiting campaign needs no repeated saves. Both adapter and benchmark listings stayed private during concurrent writes. Partial worker results remained reviewable during a retry. Automatic kit preparation waited for the matching adapter's approval.
- After [CI run 51510858877](https://github.com/simonbunge/LoRAFactory/actions/runs/51510858877), fixed ZIP path handling across hosts, process-group shutdown when only zombies remain and fresh wheel installs without a populated cache. All 35 focused tests passed locally. Interrupted CPU training resumed to step 100 and the rebuilt packages completed worker training. The next Windows run reached the worker inventory screen and exposed an unnecessary home-directory lookup. Explicit workspaces now start without a user profile. The new regression test and the Chromium inventory check passed locally. The full suite counts above precede these fixes.
- **Remaining hardware verification** — run the matching packages on separate physical machines, repeat the reviewed member workflow with a CUDA worker and confirm Linux and Windows CI for this revision. Physical multi-host access and Windows accelerator hardware were unavailable here. Previous trainer evidence remains separate.

### Managed inference servers · 0.3.0

The [operator guide](ENGINES.md), [implementation decision](LoRAFactory.md#138-managed-inference-servers--24-december-2026), [command index](CONTRACT.md) and [Mac release evidence](evidence/engines.md) describe the supported scope. The [machine-readable record](evidence/engines.json) contains the tested wheel checksum and release hashes. Verification used Python 3.12.13 on an Apple M1 Max with macOS 27.3.

| Check | Status | Evidence |
|---|---|---|
| Select and install exact upstream versions | Passed | Both live GitHub feeds returned 100 releases on the first page. Official llama.cpp b13678, b5046 and vLLM v0.35.0 with the matching Metal plugin installed in separate directories. The older release exercised the explicit local checksum step. |
| Configure and supervise servers | Passed | Simultaneous loopback servers on 18081 and 18082 completed control and adapted requests through the reviewed templates. Real browser workflows used alternate ports. [Supervisor tests](tests/test_engine_servers.py) cover collisions, leases, stale bindings, identity, process exit and owner shutdown. |
| Use the profile for a fair comparison | Passed | [Real trials](evidence/engines.json) recorded a successful activation probe, two measured trials and one matched pair for both Metal engines and the llama.cpp CPU target. Base-only llama.cpp trials also passed. The direct harness requires a fresh probe after restart. |
| Installation and removal safeguards | Passed | [Installer tests](tests/test_engine_installs.py) cover checksum drift, exact build numbers, archive safety and interrupted installation. Removing the CPU installation left the three original test installations verified. |
| Browser, MCP and packaging | Passed | HTTP and authenticated MCP previews matched. The 0.3.0 wheel passed both live engine browser checks, simulated deployment, packaged assets, offline navigation and stdio transport. Lightweight suite 266 passed, ML-enabled suite 278 passed. |
| Physical inference on other hosts | Blocked | Requires other hardware. Use the [shared check](evidence/engines.md#reproduce-against-a-real-release) with the host's installation. Linux and Windows inference, Intel Mac, CUDA, Vulkan and vLLM CPU remain unverified. The [CI matrix](.github/workflows/verify.yml) covers portable regressions. |

### Previous release

- LoRAFactory 0.2.1 uses shared runtime recipes in the UI, validation, command-line checks and browser verification. [Agent instructions](TRAINER-CHECK.md) apply to both accelerators. See [§13.7](LoRAFactory.md#137-unsloth-trainer-implementation--23-december-2026) for the decision and rationale.
- The [application checks](evidence/release.md) passed 127 tests in the lightweight environment and 139 with ML enabled on macOS 27.3 arm64, Apple M1 Max, Python 3.12.13. An isolated wheel passed offline browser and authenticated MCP tests.
- [Apple Silicon](evidence/unsloth.md) and [Linux NVIDIA](evidence/unsloth-cuda-linux.md) hardware checks passed on the recorded fixtures. Windows CUDA package resolution passed; repeat the [hardware procedure](evidence/unsloth.md#remaining-hardware-verification) on Windows. See [SUPPORT.md](SUPPORT.md) for the limits.

### Cross-platform training · 0.2.1

| Check | Status | Evidence |
|---|---|---|
| Host portability | Passed | tests/test_process_portability.py covers owner locking, interruption, process cleanup and the isolated tokenizer environment. The [host workflow](.github/workflows/verify.yml) exercises real web, transport and CPU jobs. See [the latest runs](https://github.com/simonbunge/LoRAFactory/actions/workflows/verify.yml) for individual platform results. |
| Device selection and verification | Passed | [Automatic selection](evidence/unsloth-auto.json) and explicit MLX both ran on the Apple GPU. tests/test_unsloth_smoke.py and tests/test_cuda_visibility.py exercise host selection, device visibility, failure reporting and refusal to switch devices using doubles. |
| Unsloth installation and device contract | Passed | [Real MLX probe](evidence/unsloth-mlx.json) trained and loaded an adapter on the Mac. tests/test_trainer_runtime.py covers retirement, isolation, inventory and simulated drift. |
| Direct SFT, validation and 4-bit loading | Passed | [Three steps per mode](evidence/unsloth-mlx.json) with explicit split, lowest validation loss, exact native factor comparison and independent CPU PEFT reload. |
| Recovery with the correct capabilities | Passed | First-step warm start and restart from the base completed. Exact mode was rejected on MLX. tests/test_unsloth_plans.py covers both job types and altered snapshots. |
| Trans-LoRA target fitting | Passed | Two teacher-labelled rows, fresh MLX target adapter and independent changed-logit check in the [installed-wheel workflow](evidence/unsloth.md). |
| Web and MCP | Passed | [Real browser job](evidence/unsloth-browser.json) used the identical authenticated MCP preview. The job completed after the browser exited. |
| Linux NVIDIA CUDA | Passed | [RTX PRO 2000 Blackwell](evidence/unsloth-cuda-linux.md): FP16, 4-bit, restart, Trans-LoRA and browser/MCP launch. |
| Windows NVIDIA CUDA | Blocked | Requires a physical Windows NVIDIA host. Run the [hardware procedure](evidence/unsloth.md#remaining-hardware-verification); [package resolution](evidence/unsloth-packages.json) alone is not a hardware test. |

## Evidence rules

Use **Pending**, **In progress**, **Passed**, **Failed** or **Blocked**. For each pass, include the test or procedure, observed outcome and environment, or a link to a retained evidence record. For blocked items, name the missing prerequisite and the exact next verification command. Distinguish simulated provider responses from live integration results.

## M1 · Local foundation and catalogue

| ID | Acceptance scenario and expected outcome | Status | Evidence |
|---|---|---|---|
| A04 | A changed branch or local file appears after planning — The original content remains pinned or the job reports unavailable input. | Passed | tests/test_catalog.py checks changed source and immutable copy. |
| A05 | A high-performance download runs alongside a normal download — Each retains its own setting. A partial download cannot satisfy a training dependency. | Passed | tests/test_transfers.py runs concurrent isolated processes against a simulated Hub and checks both flags and partial state. test_hub_partial_copy_never_resolves_and_flags_are_per_process rejects partial dependencies. |
| A06 | An installation fails its verification — Logs and recipe remain available. Existing installations remain usable. | Passed | tests/test_service.py::test_runtime installed twice, changed one scorer, verified probe failure and intact first install. |
| A08 | An imported adapter has incomplete lineage — The declared base is preserved, unknowns are visible and unsupported combinations are explained. | Passed | test_linked_copy_change_and_adapter_lineage and scripts/check_benchmark_pair.py verify unknowns and exclusion before activation. |
| I05 | Restarting the application reconciles active work and scheduled scans without submitting duplicate jobs. | Passed | test_attempts and test_watch_dedup_review_failure_and_tick_recovery verify restart and one scan per tick. |

## M2 · First complete benchmark

| ID | Acceptance scenario and expected outcome | Status | Evidence |
|---|---|---|---|
| A11 | A matrix contains an unsupported combination — The preview counts and explains exclusions. Valid combinations can proceed. | Passed | test_worked_example_and_exclusion and scripts/check_benchmark_pair.py. Four excluded cells in the planning fixture. |
| A12 | A trial fails once and later succeeds — Progress shows one planned trial, two attempts and one eligible outcome. | Passed | test_failed_trial_retry_keeps_one_result simulates an engine error and verifies two attempts and one result. |
| A13 | A warm-up is fast and one measured case times out — Warm-up is excluded. The timeout appears in the denominator according to the frozen policy. | Passed | test_timeout_denominator_warmup_and_missing gives 1/2 with warm-up excluded. |
| A14 | A second judge evaluates retained outputs — Both score passes remain available without another generation run. | Passed | test_judge_rescores_retained_output_without_generation uses a simulated judge. CPU pair script retains both real deterministic passes. |
| A16 | A client launches a job over MCP and disconnects — The same job remains visible and controllable in the web application. | Passed | test_mcp_to_web submitted over authenticated Streamable HTTP, closed client, managed and completed import via reopened application. |
| I01 | With Node.js absent and external network access disabled, the installed application opens its catalogue and displays a previously saved benchmark comparison, including the grid and charts. | Passed | evidence/browser-assets.md documents installed-wheel checks with empty PATH, offline Chromium and real saved data. |
| I02 | The experiment editor shows the same eligible combinations and exclusion reasons as an MCP preview of the same selections. | Passed | tests/browser_comparison_check.py compares actual eligibility and unprobed adapter exclusion against authenticated MCP. |
| I03 | Reopening a saved comparison restores its baseline, filters, grouping, metric definitions and visualisation. | Passed | test_saved_view_restores_metric_definition and browser_comparison_check.py verify the task-success revision, non-default baseline, filters, grouping and chart after restart. |

## M3 · Produce adapters through direct SFT

| ID | Acceptance scenario and expected outcome | Status | Evidence |
|---|---|---|---|
| A07 | A specialist is selected for two compatible bases — The preview shows two jobs with independent outputs and shared training intent. | Passed | scripts/check_recovery.py trains two independent builds from one specialist on locally generated GPT-2. |
| A09 | Training stops after a checkpoint — The operator can distinguish exact resume, warm start and restart before choosing. | Passed | CPU reference only. scripts/check_recovery.py resumes step 2 and matches step 4 weights and losses exactly. Also cancelled a live training process after step 5 and completed step 100 through exact recovery. |
| A10 | Training and evaluation examples overlap — Affected cases are identified where possible and contaminated results are excluded from the default comparison. | Passed | test_frozen_overlap_and_multidataset_membership identifies case c and excludes it from the comparison. |
| A19 | Start a new specialist — Direct SFT is selected. Choosing a transfer method replaces irrelevant fields with its prerequisites. | Passed | tests/browser_app_check.py confirms Direct SFT default and method-specific prerequisites in a disposable browser. |

## M4 · Transfer adapters to new bases (historical through 0.5.0)

| ID | Acceptance scenario and expected outcome | Status | Evidence |
|---|---|---|---|
| A20 | Cross-LoRA has both base weights and a supported mapping but no dataset — The plan requires no task data or optimiser. The output points to the target and preserves source lineage. | Passed | test_project_real_peft_adapter_and_reload verifies no task data, source and target digests, no training checkpoint and changed logits. |
| A21 | A source tensor lacks a supported mapping — Preview identifies the tensor and blocks the affected transfer without silently dropping it. | Passed | test_cross_integration.py checks rejection of a missing GPT-2 c_attn mapping. |
| A22 | Trans-LoRA has a source adapter and demonstrations but no trained discriminator — The operator sees how to import or prepare the missing discriminator. No unfiltered fallback runs. | Passed | test_factory_preview_is_pure_and_requires_missing_discriminator verifies a blocked row. |
| A23 | Transfer a source to two targets after the original data was removed — A retained, authorised kit supports both transfers with a runnable teacher. Preparation is counted once. | Passed | evidence/trans-reuse.json records two distinct target IDs after removal, one preparation, independent kit import and a working teacher. |
| A24 | Synthetic generation reaches its budget early — The job reports the shortfall. A retry with the same inputs can reuse verified outputs. | Passed | scripts/check_trans_reuse.py observes a paused shortfall and checks that resume attempt two reuses the identical cached candidate file. |
| A25 | Compare all three candidates on one target — Each candidate uses the same target control per repetition. The separate source reference cannot act as that control. | Passed | scripts/check_three_methods.py and evidence/three-methods.json show 12 CPU trials and 9 pairs with 3 shared controls. |

## M5 · Complete experiments, runtime coverage and analysis

| ID | Acceptance scenario and expected outcome | Status | Evidence |
|---|---|---|---|
| A15 | A user selects several training datasets in a dashboard filter — Matching adapters are included once per fact, independent of the number of matching datasets. | Passed | test_frozen_overlap_and_multidataset_membership selects two datasets and returns one adapter fact. |
| A17 | An adapter fails a runtime isolation probe — The affected results are clearly invalidated with the underlying evidence. | Passed | Real switching and concurrent checks matched all seven references. test_isolation_failure_invalidates_existing_results verifies scoped invalidation with injected failure evidence. See evidence/benchmark.md. |
| I04 | Changing a dashboard grouping preserves matched observations and produces the same aggregate as the corresponding server-side comparison. | Passed | tests/browser_comparison_check.py changes grouping, compares matched IDs, totals and rendered Perspective values with analysis_comparison. test_weighted_aggregation_membership_and_raw_percentiles checks unequal denominators. |

## M6 · Discovery, distribution and release

| ID | Acceptance scenario and expected outcome | Status | Evidence |
|---|---|---|---|
| A01 | All LLM profiles disabled — Manual discovery, recipe selection, acquisition, training, deterministic scoring and reporting remain usable. | Passed | Profiles disabled in local catalogue, installation, training and comparison suites. Hub is simulated. |
| A02 | Two overlapping watches find the same revision — The inbox shows one candidate with both sources of discovery. A later revision appears separately. | Passed | test_watch_dedup_review_failure_and_tick_recovery uses simulated listings with overlapping sources and changed revision. |
| A03 | A reviewer reaches its subscription limit — The scan retains all findings. The UI shows a review failure and incurs no automatic fallback charge. | Passed | test_subscription_review_failure_keeps_all_findings simulates a quota failure. Review recorded with no fallback. |
| A18 | A destination changes after publication review — Submission stops for a refreshed comparison. No unreviewed overwrite occurs. | Passed | test_publication_stops_on_changed_head uses a simulated Hub. No publication attempted. |
| A26 | Inspect or publish a transfer made through MCP — The web UI shows the same target, method and lineage. Publication excludes private transfer inputs by default. | Passed | tests/test_catalog.py authenticates MCP, inspects transfer metadata via web API and verifies private exclusions using simulated Hub. |

## M7 · Distributed execution and review

The statuses below describe the [recorded configuration](evidence/distributed.md). A local test with distinct processes verifies communication on one machine. Physical multi-host and cross-platform coverage are tracked separately.

| Case | Scenario | Status | Evidence |
|---|---|---|---|
| A27 | Lightweight centre, worker inventory and device pinning | Passed on one host | tests/test_workers.py, tests/test_hardware.py, tests/test_distributed.py, tests/browser_fleet_check.py, scripts/check_worker_engine.py |
| A28 | Code approval, credential separation, denial, expiry and revocation | Passed | tests/test_users_devices.py, tests/check_worker_enrollment.py, tests/browser_users_check.py |
| A29 | Stable user profiles and deduplicated counts | Passed | tests/test_users_devices.py and tests/test_distributed_ml.py record one training contribution and two measured trials. tests/test_distributed_transfer.py covers projection and target training. |
| A30 | Manifest review, resumable files and lease boundaries | Passed | tests/test_worker_files.py, tests/test_worker_operations.py, tests/test_distributed.py |
| A31 | Production methods, checkpoints, inference and paired trials | Passed on one host | tests/test_distributed_ml.py, tests/test_distributed_transfer.py, scripts/check_worker_engine.py, tests/browser_execution_check.py |
| A32 | Benchmark workload curation, immutable versions and frozen history | Passed | tests/test_workloads.py, tests/browser_workloads_check.py |
| A33 | Separate server and worker artifacts | Passed on macOS | tests/test_releases.py, scripts/build_releases.py, scripts/check_releases.py and dist/releases/SHA256SUMS. Linux and Windows checks configured in CI. |
| A34 | Own-worker assignment and administrator-only local execution | Passed | tests/test_authorization.py, tests/test_accounts.py, tests/test_account_transport.py, tests/test_distributed_ml.py, tests/browser_member_check.py |
| A35 | Private evidence, release filtering, rejection and concurrent decisions | Passed | tests/test_approvals.py, tests/browser_approvals_check.py, tests/test_authorization.py, scripts/_fixture_approvals.py |
| A36 | Bulk entry, budget, immutable review, progress and cancellation | Passed | tests/test_campaigns.py, tests/browser_campaigns_check.py, tests/test_campaign_ml.py |
| A37 | One base with multiple specialists and independent review gates | Passed | tests/test_campaign_ml.py runs actual CPU training for two specialists. tests/test_campaigns.py simulates interruption between enqueue and state update. |
| A38 | Role changes, retry of submitted reviews and idle campaign writes | Passed | tests/test_campaigns.py covers permission loss before dispatch and after enqueue, identical retries after input changes and unchanged waiting branches. |
| A39 | Concurrent reads and approval of successful children during a retry | Passed | tests/test_approvals.py uses separate SQLite connections and the original attempt history. |
| A40 | Historical through 0.5.0 · Approval before automatic kit preparation and restricted holdout transfer | Passed on one host | tests/test_validation.py, tests/test_distributed.py, tests/test_approvals.py and tests/test_distributed_ml.py cover local and worker preparation, rejection and real discriminator fitting. |

## Release review

- [x] The packaged application launches in a clean environment using the documented command.
- [ ] Every screen in §1.2 and operation in §10.2 has an implementation and verification reference.
- [x] Direct SFT, imported adapter comparison and retention of historical results have local evidence.
- [x] The support matrix identifies tested and unverified hardware, model pairs, connectors, isolation levels and external services.
- [x] The handover includes setup, operation, recovery, remaining gaps and reproducible verification commands.

Screen and §10.2 capability groups are mapped in [CONTRACT.md](CONTRACT.md). Full behavioral coverage remains open. See [support limits](SUPPORT.md) and [current verification](evidence/distributed.md).
