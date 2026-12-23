# LoRAFactory · implementation sequence

Use this guide with specification v1.2. Implement every section, including behaviours without a numbered acceptance scenario. Milestones establish order and verification points. Continue automatically after each one.

## Engineering defaults

For a new project expose a console entry point through `uv run lorafactory`. Provide `--help`, a configurable data directory, local binding by default and an option to start an isolated instance. Keep the core installation lightweight enough to browse the catalogue and past results without ML dependencies. Commit the dependency lock and include asset licences.

Keep transport, application logic and execution separate inside one application. A practical division is:

| Area | Owns |
|---|---|
| Application services | Validation, permissions, plans, compatibility, state transitions and comparison rules |
| Interfaces | HTTP, MCP, scheduler callbacks and progress events calling the same services |
| Persistence | SQLite migrations, transactions, content manifests, cache locations and retained files |
| Execution | Resource reservations, subprocess lifecycle, worker communication and stage recovery |
| Connectors | Provider-specific acquisition, installation, training, transfer, inference, harness, runner and scoring behaviour |
| Browser | PrimeVue screens, selection state, previews, event rendering and the Perspective component |

These are responsibility boundaries within a single project. Keep implementation choices local. Introduce storage incrementally as each feature needs it. Section 11 is a logical dictionary. Map concepts to physical storage with the simplest design that preserves identity, history and relationships.

For a new repository, start with a small CPU-capable Transformers and PEFT path for local inference and SFT. Generate a tiny model and tokenizer locally for integration tests. Aim for Apple silicon support via MLX-LM and support a separately registered CUDA worker. Verify formats and capabilities for each combination. These are suggested connector choices under §12.3. Record alternatives and actual support in a compatibility table. Never assume one runtime can load another runtime’s adapter format.

## M1 · Local foundation and catalogue

**Read §§1–3, 9–11 and 13.**

1. Package a working FastAPI application, local assets and Vue shell. Implement Overview, Library, Jobs and Settings against persisted data. Reuse PrimeVue controls. Expose pending, empty, unavailable and error states.
2. Create versioned migrations and a managed data directory. Distinguish source identity, source revision, logical asset, physical build, artifact and local copy. Pin content hashes. Implement local import, verification, copy tracking and dependency-aware eviction.
3. Implement a durable job lifecycle with idempotent submission, dependencies, attempts, leases, cancellation, logs, reconnectable progress and restart reconciliation. Use one initial local worker. Keep long-running work out of HTTP request handlers.
4. Register a real installation from a pinned recipe, probe it, capture evidence and keep failed installations out of selection. Provide equivalent catalogue and job operations through MCP.

**Demonstrate.** Import a tiny local base, adapter and dataset. Restart the application. Show the same assets and lineage in the UI and MCP. Interrupt and retry an acquisition. Confirm the partial copy never satisfies a job and eviction does not erase history.

## M2 · First complete benchmark

**Read §§5–7, 9–10 and 13.2–13.3.**

1. Implement a versioned custom workload with deterministic scoring and held-out cases. Start in direct inference mode. Pin the runner, scoring rule, generation settings, worker snapshot and engine.
2. Build the matrix editor through preview, eligibility, freeze and launch. Include a target base control and an imported adapter. Verify that the selected adapter actually becomes active. Preserve blocked combinations and explanations.
3. Persist case outputs, individual requests, warm-ups, failures and score passes. Implement server-side matched comparisons, a real Perspective grid and chart, case drill-down, saved views and CSV and JSON exports.
4. Expose equivalent MCP actions. Use the same command handler for every launch, regardless of channel. Keep trial records durable when the client disconnects.

**Demonstrate.** One condition, one adapter, one control, three repetitions and four measured cases per trial produce six trials, 24 measured case executions and three matched trial pairs. A retry adds an attempt only. A second scoring pass reuses the outputs. Reopen the comparison after restart with external network access disabled. These counts describe the expected behaviour of a proposed test fixture.

## M3 · Produce adapters through direct SFT

**Read §§4.1–4.4, 4.7 and 11.3.**

Implement the dataset formats in §4.1, mapping, previews, loss masks, deterministic splits, weighted mixes, overlap checks and reusable specialists. Add the Factory UI and matching MCP operations. Make direct SFT the default. Show the effective trainer configuration and explain rejected combinations before submission.

Run the trainer in its own pinned environment. Capture metrics, save checkpoints, distinguish exact resume from warm start, select and validate an adapter, then register the resulting build with its complete provenance. Link directly to the experiment designer with the matching target preselected.

**Demonstrate.** Train a tiny adapter through the real trainer. Reload it independently and verify a change in target outputs or logits under controlled conditions. Compare against the unadapted target on held-out cases. Quality improvement is an empirical result and is never a test prerequisite. Exercise a two-base batch and a checkpoint interruption.

## M4 · Transfer adapters to new bases

**Read §§4.4–4.7, 6.4, 7, 10 and 11.3.** Implement the shared source-to-target preview, per-method input validation, resource estimates, frozen manifests, stage evidence and recovery before adding the two execution paths.

### Cross-LoRA

Consult the paper linked in §4.5. Implement rank-truncated weight decomposition, subspace alignment and projection for explicit supported tensor mappings. Record input and output shapes, separate decomposition and adapter ranks, precision, scaling, module coverage and error diagnostics. Check dimensional consistency before execution. If a heterogeneous mapping is underspecified, identify the missing rule and keep that pair unsupported until verified.

Validate against an independent small numerical reference, including a known projection and an incompatible pair. Exercise a real compatible pair and verify that the target loads the exported adapter. Include a supported unequal-shape case where the mapping has been validated. Treat missing heterogeneous support as a documented gap. Copying, reshaping, padding or renaming source weights does not implement Cross-LoRA.

### Trans-LoRA

Consult the paper linked in §4.6. Add optional kit preparation to source SFT and independent kit import. Train and validate the discriminator on real and synthetic task inputs. Retain permitted demonstrations, filter settings and provenance. Ensure kit preparation failure cannot invalidate an otherwise successful source SFT run.

Implement generation, discriminator rejection sampling, overlap checks, source-adapter teacher labelling, frozen synthetic data and fresh target SFT. Track quotas and stage costs. Release model memory between stages when needed. Resume from verified intermediate artifacts after an interruption. Never substitute generator completions for missing teacher answers.

**Demonstrate.** Complete one real small transfer through each path. Exercise missing mappings, missing discriminator, budget exhaustion and kit reuse across targets. For one target, direct SFT, Cross-LoRA, Trans-LoRA and a shared control yield 12 trials at three repetitions. Report source-model comparisons separately. Preserve the option to benchmark both transfers without direct SFT when original task data is unavailable.

## M5 · Complete experiments, runtime coverage and analysis

**Read §§3, 5–7, 9 and 13.**

- Add registered remote workers via the API, hardware snapshots, capability evidence, bounded resource claims and stale-attempt fencing. Verify the protocol with two local worker instances in temporary roots. Record physical hardware support separately.
- Complete the runtime workflow from recipe review to installation, probes, conversion and retirement. Support a second genuine engine integration and at least one real agent harness with an explicitly bound endpoint, a fresh workspace and tool traces.
- Implement the standard benchmark connector, custom prompt, agent and performance modes, all matrix selection modes and independent scoring. Apply the specified sandbox requirements before running generated tests. A development fixture must remain labelled as such.
- Exercise static adapters, composition, switching and concurrent sessions according to capability evidence. Compare repeated-prefix requests with isolated references. Failed isolation invalidates the affected comparison. An unverified capability stays unknown.
- Complete the metric dictionary and dashboard behaviours in §7, including exclusions, traces, paired deltas, saved comparisons, re-scoring, cost attribution and exports. Recalculate percentiles from underlying observations. Guard against duplicate measurements from membership filters.

**Demonstrate.** Reproduce the planning counts from §6.2 without launching a full hardware sweep. Exercise the retry, coverage, isolation and multi-dataset edge cases. Show a real harness task and an independently scored result. Document the precise isolation boundary used.

## M6 · Discovery, distribution and release

**Read §§1–3, 8–10 and 12–13.**

1. Complete Hub search, gated and partial downloads, cache reconciliation, per-process transfer settings, scheduled watches, cursor recovery, deduplication, manual review and optional LLM triage. Keep assisted installation, discovery and judging independently configurable. Enforce destination permissions and budget limits.
2. Build publication preview with file diff, provenance, visibility, licence, private-data exclusions and expected remote head. Execute only after an explicit action bound to that preview. Verify conditional writes, conflicts and recovery from a lost acknowledgement against an isolated test service. Never push a real repository as part of acceptance.
3. Audit all screens in §1.2 and every MCP operation in §10.2. Use authenticated Streamable HTTP for MCP and provide a thin stdio bridge for local clients where useful. Route both through the same application instance so the bridge cannot start a second scheduler. Confirm one shared implementation of scopes, validation, idempotency, audit events, cancellation and error handling. Finish backup, restore, retention and recovery.
4. Package the application and install the built distribution into a clean environment. Verify local launch and the offline interface using the installed package. Check the browser asset manifest, relative paths, WebAssembly loading and absence of external requests. Use a disposable test browser when available. Never control the operator’s personal browser.
5. Complete [ACCEPTANCE.md](ACCEPTANCE.md). Document launch, configuration, supported runtimes, the first comparison, training and transfer prerequisites, MCP setup, backup and known gaps. Provide exact commands that worked in the tested environment.

## Verification and final handover

Maintain a fast offline suite plus separately selectable connector and hardware checks. Prefer `uv run pytest` for the offline suite in a new project. Provide repeatable commands and small fixtures. Include fresh installation and migration from the previous supported metadata version once one exists.

| Evidence | What it can establish |
|---|---|
| Unit and contract tests | Planner counts, state transitions, scoring arithmetic, invalid inputs and provider error handling |
| Local process integration | Real API and MCP traffic, persistence, recovery, training, inference and transfer on small fixtures |
| Packaged browser checks | Usable controls, grid and chart rendering, view restoration and offline asset loading |
| Hardware and live integration checks | Only the runtime, model, format, hardware or service combination actually exercised |

Record failed and unavailable checks separately. Use mocks for controlled error paths and external side effects. A mock cannot prove successful training, numerical transfer, activation, visual rendering or hardware support. If a dependency is unavailable, complete the implementation and all feasible checks, leave an executable verification command and mark the affected requirement unverified.

A release is complete when the user can operate the §1.2 workflows, each §10.2 action is supported, every applicable documented behaviour has evidence, and the 31 acceptance scenarios pass. A green unit suite alone cannot establish release readiness. Return a precise partial status if anything remains.
