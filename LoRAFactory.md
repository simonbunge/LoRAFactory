# LoRAFactory
## Functional and implementation specification · v1.2 · 23 December 2026

**Product decision** — Build a conventional web application for producing, testing and comparing LoRA adapters. An operator can complete the entire workflow with forms, tables and a job queue. MCP clients use the same commands and queries. Optional LLMs review discoveries, help prepare installations and judge selected workloads. Direct SFT remains the default. Cross-LoRA and Trans-LoRA allow operators to reuse existing specialists on new base models.

**Primary outcome** — Answer “Which specialist improves this base model, on which tasks, and at what cost in speed and memory?” Every displayed difference must lead back to the measured outputs, exact input files, software builds, configuration and machine.

Sections 1–12 define product behaviour, logical metadata and acceptance criteria. Section 13 records the agreed implementation for the first release. The dated trainer amendment in §13.7 records the Unsloth decision for LoRAFactory 0.2.1. The metadata dictionary remains independent of the physical storage layout.

**24 December 2026 amendment.** The [managed engine contract](#138-managed-inference-servers--24-december-2026) and [distributed execution contract](#139-distributed-execution-and-contributors--24-december-2026) extend the v1.2 baseline. The latter specifies the server and worker roles, contributor identity, device authorisation, separate releases and workload curation. The corresponding acceptance cases are A27–A33. [User access, release review and bulk jobs](#1310-user-access-review-and-bulk-execution--24-december-2026) add A34–A37.

### Contents

1. [Product and navigation](#1-product-and-navigation)
2. [Discovery and acquisition](#2-discovery-and-acquisition)
3. [Workers, cleanrooms and software](#3-workers-cleanrooms-and-software)
4. [Data preparation and the adapter factory](#4-data-preparation-and-the-adapter-factory)
   - [Choose a production method](#44-choose-how-to-produce-an-adapter)
   - [Cross-LoRA](#45-cross-lora-weight-projection)
   - [Trans-LoRA](#46-trans-lora-transfer-through-synthetic-examples)
5. [Workloads and scoring](#5-workloads-and-scoring)
6. [Experiment designer and execution](#6-experiment-designer-and-execution)
7. [Metrics and dashboard](#7-metrics-and-dashboard)
8. [Publication](#8-publication)
9. [Jobs, permissions and recovery](#9-jobs-permissions-and-recovery)
10. [Application services and MCP](#10-application-services-and-mcp)
11. [Metadata dictionary](#11-metadata-dictionary)
12. [Acceptance and delivery](#12-acceptance-and-delivery)
13. [Implementation architecture](#13-implementation-architecture)

## 1. Product and navigation

### 1.1 Operating model

Start with one workspace and a shared catalogue. A worker on the same machine is sufficient. Register additional workers for other hardware, operating systems or isolated execution. A Mac can host the UI and run Metal benchmarks while a separate CUDA worker trains adapters. Workers receive pinned job manifests and report events through the service.

The catalogue identifies content separately from its location. Model weights, prepared data, environments, logs and traces can move between workers without changing their provenance. The deployment supports native workers without a Docker requirement. Isolation strength is explicit per installation.

| Product concept | Definition | Example |
|---|---|---|
| Specialist | Reusable task objective with one or more production recipes | Code repair by SFT or transfer from a prior adapter |
| Adapter | Named family of learned deltas with one or more versions | Code repair specialist for model A |
| Build | Exact loadable files in a particular encoding | Model A in BF16 or Q4, adapter in PEFT or converted format |
| Engine | Software serving inference | An exact build of llama.cpp or another supported server |
| Harness | Optional application using the engine, including its tool loop | A pinned coding agent, or direct inference when absent |
| Runner | Software that presents cases and collects outputs | A benchmark package or the built-in custom runner |
| Scorer | Implementation that evaluates outputs | Unit tests, exact match or a configured judge |
| Condition | All factors held fixed for one adapter comparison | Same model build, software, machine, protocol and workload |
| Cell | A condition paired with one adapter selection | Base alone, one adapter or an explicit group |
| Trial | One planned repetition of a cell | Repeat 2 with seed 41 |
| Attempt | One execution of a job | First process failed, retry succeeded |

### 1.2 Screens and actions

| Area | Main view | Actions and detail |
|---|---|---|
| Overview | Active jobs, unavailable workers, free storage, new findings, recent experiments | Resume interrupted work, open failed step, inspect pending decisions |
| Discover | Watches and a deduplicated inbox | Schedule, run now, pause, inspect evidence, shortlist, dismiss, acquire |
| Library | Models, adapters and datasets with version and variant selectors | Import, download, verify, locate copies, inspect lineage, evict copy |
| Workers | Connected and offline machines, contributors, hardware, software, capacity, reservations and jobs | Inspect snapshots, probe and choose an execution host |
| Approvals | Pending, approved and rejected adapter and benchmark candidates | Inspect evidence, approve or reject a selection, review decision history |
| Bulk jobs | Administrator queue for server-side training and benchmarking | Enter multiple jobs, review dependencies, submit and monitor a campaign |
| Users | Contributor ID, name, profile picture, role, access status, training and benchmarking totals and linked workers | Create, edit, disable or restore a contributor, manage roles and credentials, assign local credit and approve, deny or revoke a device |
| Engines | Installed llama.cpp and vLLM releases and server profiles on the selected worker | Choose version and target, install, review launch command, configure port, start, inspect logs, stop and remove |
| Runtimes | Workers, component releases, recipes and installations | Detect, review, build, probe, compare, retire |
| Factory | Specialists, training mixes, source adapters, transfer kits and batches | Select SFT, Cross-LoRA or Trans-LoRA, preview, run, recover and compare outputs |
| Workloads | Standard and custom workload versions, cases and scoring rules | Import, author, validate, dry-run, version |
| Experiments | Matrix editor, eligibility report and execution grid | Preview, freeze, launch, pause dispatch, cancel, retry, clone, re-score |
| Results | Saved comparisons, pivot table, charts and trial details | Filter, pin baseline, compare, drill down, export |
| Jobs | Unified queue, dependency tree and attempt logs | Inspect inputs, cancel, retry, follow live events |
| Publish | Candidate files and publication history | Preview, confirm target and visibility, push, verify remote commit |
| Settings | Connections, agent profiles, cache roots, resource limits, access | Test connections, choose defaults, manage worker and MCP access |

Every list supports search, sort, filters and a link to the current selection. Detail pages link upstream to inputs and downstream to uses. Large selections show the number of matching records before applying an action. A failed operation retains the form and highlights actionable errors. Long operations survive closing the browser.

### 1.3 Default boundaries

- Direct SFT supports LoRA and quantised-base training. Cross-LoRA and Trans-LoRA support depends on the connector and model pair. Hyperparameter sweeps use explicit lists. Autonomous tuning, full-weight training and preference optimisation are outside this release.
- Imported and locally trained adapters share the same benchmark workflow. Publication is optional and independently initiated.
- Agent profiles are optional for discovery, installation assistance and judge scoring. Trans-LoRA uses explicitly configured task models for synthesis, filtering and teaching. These roles are independent of agent profiles. No operator-written prompt is required to create a job.
- Named software in examples illustrates a role. A connector must pass its contract tests before the UI offers its capabilities.

## 2. Discovery and acquisition

### 2.1 Watches and review

**D01 · Configure.** A watch has a name, enabled flag, five-field cron expression, IANA time zone, target kinds, Hub account, query, initial lookback, overlap interval, maximum candidates per scan and optional reviewer. Show the next three local firing times. Offer separate filters for new repositories and changed revisions. Allow authors, terms, exclusions, tags, language, task, architecture, parameter range, base lineage, licence and file format. Apply unsupported remote filters locally. Unknown metadata is visible and configurable as include, exclude or review.

**D02 · Collect.** On a scheduled tick or manual run, persist a query snapshot. Enumerate model and dataset listings separately. Inspect tags, model cards, adapter configuration and file paths to identify adapters within model repositories. One revision can yield multiple findings. Show ambiguous classifications with evidence and allow corrections. Resolve identifiers to full commit hashes before scheduling acquisition.

**D03 · Deduplicate.** Suppress duplicate scheduled ticks by watch and instant. Use provider, repository type, repository ID, revision, subpath and asset kind for inbox identity. Retain all matching watches. Carry dismissals for that revision, surface a new revision separately. Support muting the entire source. Advance the watermark only after all pages in the interval are accounted for. Resume truncated scans from a cursor or replay the overlapping interval. Recover a missed schedule with one catch-up scan. Display partial coverage and last successful scan.

**D04 · Review.** Apply deterministic filters first. Send only permitted metadata to the selected profile. Require structured output containing relevance, suggested domain, possible base, confidence, evidence references, concerns and recommended disposition. Validate against source facts and retain the profile revision, reported model, usage and response. A review failure leaves a reviewable finding. It cannot lose a discovery or cause a download. Treat repository text as untrusted input.

**D05 · Connections.** Store separate Hub, reviewer, installer and judge selections. Profiles may share a connection. A connection selects provider, API endpoint, local service or supported subscription integration, credential reference, limits and timeout. Test capabilities on save. Offer subscription access only through an available provider-supported connector. Show an unavailable feature explicitly. Never silently switch providers or spend API credit on a subscription failure.

### 2.2 Acquire and manage assets

1. **Identify.** Accept a Hub `owner/repository` identifier, repository type, optional branch, tag or commit, and optional subpath or file selection. Support multi-line bulk entry. For local datasets choose a worker and an authorised file or directory, or upload through the browser. A server cannot infer a client filesystem path.
2. **Resolve.** Display the exact commit, files, estimated additional bytes, known licence and access requirements. Select one complete weight variant, including its shards, index, configuration, tokenizer and template where applicable. Show missing or ambiguous dependencies before execution. A changed branch after preview requires either using the pinned commit or a new preview.
3. **Transfer.** Choose worker, cache and normal or high-performance mode for each Hub job. Use `hf download` or the Hub library with a pinned revision. Set `HF_XET_HIGH_PERFORMANCE=1` only in the selected transfer process. Show bytes transferred, cache hits and progress when available. Keep partial results unverified. Distinguish gated access, missing files, expired credentials, insufficient space and transient errors.
4. **Register.** Compute a sorted manifest of relative paths, sizes and content hashes. Record its digest and physical locations. Snapshot local data into managed storage by default. For linked data recheck the manifest before use. A changed file produces a new version. Record original paths privately. Discover existing Hub cache snapshots without copying weights.
5. **Maintain.** Verify, locate, copy to another worker or remove a selected replica. Show affected jobs, shared files, recoverability and estimated reclaimable space. Block removal of leased files. Use cache-aware deletion, retain source history and mark external deletions as missing. Reacquire exact inputs where possible. Never substitute a newer commit.

A discovered source can exist without downloaded bytes. A model version may have multiple builds from different repositories. Only combine them under one version when lineage is supported by evidence. A changed fine-tune or a merged model creates a new model version even if its architecture matches.

## 3. Workers, cleanrooms and software

### 3.1 Worker inventory

The central server owns all configuration, policy and accumulated evidence. One or many independent clients check in as described in §13.9. They pull work from the centre, which remains usable without any locally installed ML runtime. Choosing an executor applies to execution screens. It never changes the catalogue, user registry or experiment history being viewed.

A worker reports identity, heartbeat, platform, OS build, CPU, unified or system RAM, accelerator identities and memory, drivers, runtime versions, available disk, supported isolation methods and current reservations. Store an immutable machine snapshot for each change affecting reproducibility. Keep live telemetry separate. Show offline workers and the last observation time. Reserve unified memory once on shared-memory machines.

### 3.2 Installation workflow

| Step | Required behaviour |
|---|---|
| Select | Choose component role, repository or package, exact release or commit, target worker, platform and isolation level. Record the resolved source. |
| Inspect | Read release assets, manifests, lockfiles, build instructions and upstream documentation. Prefer a known recipe. Otherwise derive candidate steps from evidence, with optional agent assistance. |
| Review | Show prerequisites, ordered commands with working directories, source links, requested access, expected outputs, test commands and unresolved decisions. Permit edits and save a new recipe revision. |
| Build | Execute in a fresh root with controlled environment variables and declared mounts. Acquire pinned dependencies, capture toolchain and lockfile, produce a build manifest and keep logs. Never repair the host globally as a side effect. |
| Probe | Verify actual version, startup, shutdown and the relevant role contract. Store capabilities, evidence, failures and limits. Only a verified installation becomes selectable. |
| Maintain | Rebuilding creates a new installation. Retiring prevents new use. Preserve referenced manifests and allow reproduction against a matching worker. |

Distinguish dependency isolation (for example a native build directory or `uv` environment) from an OS sandbox or VM. Display which filesystem, network, process and device controls actually apply. A virtual environment alone is insufficient for untrusted code. Fail closed when a job requires controls the worker lacks. Native Metal execution can use a trusted native installation with a fresh per-trial workspace.

### 3.3 Connector contracts

| Role | Required operations | Probe evidence |
|---|---|---|
| Trainer | Validate, compile effective config, train, stream progress, export checkpoint, report resume support | Short fixture trains and exported delta can be loaded |
| Engine | Start, health, load base, generate or serve, inspect active model, stop | Supported formats, architecture, quantisation, context, streaming and token counters |
| Harness | Start fresh session, bind endpoint, issue task, capture tool events, stop | Endpoint actually used, tools allowed, workspace reset, timeout handling |
| Runner | Enumerate fixed cases, prepare fixtures, execute, emit outputs | Stable case IDs, sample count, reproducible selection |
| Scorer | Validate references, score, aggregate and identify missing values | Known correct, incorrect and timeout fixtures |
| Cross-LoRA projector | Resolve weight mappings, align subspaces, project updates and export | Known tensor mapping and scaling, target shape and load checks, rejection of unsupported pairs |
| Trans-LoRA workflow | Prepare or import a task discriminator, generate, filter, label and train | Known accept/reject decisions, verified teacher adapter, traceable input/output pairs and target checkpoint |
| Converter | Validate source and target, transform, emit manifest, check load | Source and output hashes, actual target encoding |

Engine probes distinguish offline merge, static load, runtime switching, concurrent per-request isolation, composition, prefix-cache isolation and speculative decoding with adapters. Each capability is **verified**, **unsupported** or **unknown** for the tested combination. Generic LoRA support implies none of the advanced behaviours. Store probe time and scope. Invalidate evidence on relevant build or hardware changes.

## 4. Data preparation and the adapter factory

### 4.1 Prepare data

**F01 · Inspect.** Support Hub dataset configurations and splits, and local JSONL, JSON, CSV and Parquet. Show schema, counts where known, sample rows, nulls, length distribution, languages, licences and provenance. Record parsing settings. Handle invalid rows with row-level diagnostics and a downloadable rejection list. Require an explicit choice to drop or repair rows.

**F02 · Map.** Map instruction/input/output, prompt/completion or role-based conversations to messages. Expose system text, tool calls, tool responses, assistant loss masking, EOS behaviour and field transforms. Render one selected example with the actual tokenizer and chat template. Show which tokens contribute to loss and which would be truncated. Flag unsupported roles and samples with zero supervised tokens.

**F03 · Freeze.** Select subset, split, filters, row range or sample, deduplication, deterministic seed and optional group key for splitting. Materialise the prepared slice and a row manifest containing source row IDs, grouping key and normalised example hashes. Record preprocessing version and exclusions. Reuse a slice across trainers when the representation is compatible. Tokenised caches additionally depend on tokenizer, template, length, packing and masking.

**F04 · Mix.** Add one or more train slices with positive weights and optional validation slices. Specify total draws or epochs, replacement, seed, shuffle and sampling strategy. Display normalised proportions and effective counts. Store the realised sample order or sufficient generator state to reproduce it. Validation is excluded from gradient updates. Reject overlap between training and validation unless corrected. Check known training examples against benchmark cases using hashes and group IDs. Mark unknown lineage as unaudited and expose overlap counts. Exclude contaminated results from the default comparison.

### 4.2 Define the reusable specialist

A specialist describes the task to reproduce on a new base. A revision pins the objective and the selected production recipes. Direct SFT uses a data mix and training preset. Transfer recipes reference an existing source adapter and method-specific settings. The operator can create a specialist from an imported adapter without inventing a mix. Sections 4.2–4.3 describe direct SFT. Sections 4.4–4.7 cover method selection and transfer.

Example — Build one code repair specialist from a weighted mix of bug reports and verified patches. Train it on two different bases. The result is two separately traceable adapter versions. Selecting the specialist in an experiment resolves the matching trained adapter for each base. Missing or ambiguous matches remain visible.

| Preset group | Controls |
|---|---|
| Adapter | LoRA method, rank, alpha, dropout, bias, target modules, saved modules, per-layer overrides |
| Base loading | Compute dtype, training-time quantisation, device selection, memory budget, gradient checkpointing |
| Data | Template, tokenizer override, maximum length, truncation, packing, loss mask and validation policy |
| Optimisation | Optimiser, learning rate, schedule, warm-up, weight decay, gradient clipping, micro-batch, accumulation, epochs or steps |
| Run policy | Seeds, evaluation and save cadence, early stopping, selection metric and direction, retention, time limit and reporting |

**F05 · Compile.** Resolve architecture-dependent module names and shape constraints against the chosen build. Explain unsupported targets, rank limits, memory estimates, missing data and incompatible trainer options. Display effective batch size, trainable parameters, estimated tokens and steps where determinable. Preserve supplied settings, inherited defaults and final backend-native config. Unknown estimates stay unknown. Require a new preview after an effective change.

### 4.3 Direct SFT and checkpoint selection

1. Select specialists, bases, trainer installations, preset variations and seeds. Choose full cross product or explicit matched rows. A preset variation becomes a new specialist revision for that batch. Preview eligible jobs and exclusions, estimated resources and existing identical jobs. Offer reuse or intentional repeat.
2. Queue one job per resolved combination. Reuse verified preparation artifacts. Permit independent combinations to proceed when another fails. Show complete, running, blocked and failed counts. Store the batch identifier on each job.
3. Stream step, epoch, train and validation losses, learning rate, tokens per second, memory, elapsed time, checkpoint events and logs when reported. A chart gap means unavailable telemetry. A worker failure preserves all complete checkpoints.
4. Select the best valid checkpoint by the frozen rule or explicitly choose one. If no validation exists, offer final or manual selection. Distinguish optimiser and RNG resume state from an inference-ready adapter. Verify exported files and run a load check before offering the build for inference.
5. Register every retained adapter version with its exact base, training attempt, step, data lineage and configuration. Allow conversion to a new build while retaining the source. A merged derivative is a new model with provenance and a separate comparison path. Never describe it as a live adapter.

For imported adapters, parse the configuration and weights, preserve the declared base even if unresolved, and show what is known about rank, targets, tensor dimensions, tokenizer changes and origin. Missing training data or a missing commit remains unknown. Never fabricate a training job. A matching architecture alone is insufficient evidence of compatibility.

### 4.4 Choose how to produce an adapter

**F06 · Method selection.** Default to direct supervised fine-tuning (SFT). Also offer **Cross-LoRA** and **Trans-LoRA** from the Factory and from an adapter’s **Transfer to another base** action. Show relevant fields only. The selected method determines what the operator must supply.

| Method | Required inputs | Work performed | Result |
|---|---|---|---|
| Direct SFT | Target base, prepared training mix, trainer and preset | Fit the adapter on the selected examples | Target adapter from a training checkpoint |
| Cross-LoRA | Source adapter, accessible source and target base weights, supported module mapping and projection preset | Align weight subspaces and project the adapter update without task data or gradient training | Target adapter from a projection run |
| Trans-LoRA | Runnable source base with its adapter, task demonstrations, trained task discriminator, generator, target base and training preset | Generate and filter inputs, obtain teacher completions and train a fresh target adapter | Target adapter from a distillation checkpoint |

An imported adapter can be a source. Access to its original training dataset is optional at transfer time. A Hub adapter alone does not guarantee that either method is available. List missing assets and unsupported model pairs in the preview. Never switch methods implicitly. Keep importing, changing file format, merging weights and transferring across bases as separate actions.

**F07 · Batch planning.** Choose one or more source adapters, target builds, methods and preset variants. Offer matched rows or a cross product. Resolve every source against its own base. Show eligible and blocked combinations, dependencies, reusable preparation, expected resource peaks and available cost estimates. A direct SFT reference for a given target and recipe is shared across source adapters. Repetitions are explicit. Freeze the selected method, connector, artifacts and settings before launch.

### 4.5 Cross-LoRA weight projection

Use the [Cross-LoRA method by Xia et al.](https://arxiv.org/abs/2508.05232). The transfer itself requires neither training examples nor a running inference server. Subsequent quality assessment requires a workload.

1. **Resolve the weights.** Pin the source adapter and the source and target weight revisions. Inspect tensor names, dimensions, layer counts, module types, encoding and scaling. Require a supported numerical representation for each weight. Surface any proposed dequantisation, its precision and additional memory before launch.
2. **Review the mapping.** Show the source and target layer and module pairs, shape changes, coverage and unmapped updates. Require an explicit supported mapping for unequal depths, fused projections or expert layouts. An unresolved source update blocks the standard transfer. The system must never silently drop or pad tensors.
3. **Align and project.** Use rank-truncated singular value decomposition of the corresponding base weights and Frobenius-optimal subspace alignment (LoRA-Align). Project the source update into the target weight space (LoRA-Shift). Keep decomposition rank, source adapter rank, exported rank and scaling distinct. Record algorithm revision, numerical precision and any approximation.
4. **Verify and register.** Report mapped modules, progress, elapsed time, peak memory, non-finite values and reconstruction error where available. Verify exported shapes and scaling and perform a target load check. Register a new adapter bound to the target base with a link to the projection run. Preserve the original adapter unchanged.

Cache reusable decompositions by exact weight content, module, numerical settings and implementation revision. Changing a source adapter alone can reuse a matching base decomposition. A successful load establishes technical compatibility. Only measured results establish task quality.

### 4.6 Trans-LoRA transfer through synthetic examples

Use the [Trans-LoRA method by Wang et al.](https://arxiv.org/abs/2405.17258). It needs limited task examples at transfer time and an existing filter trained using real task inputs. Distinguish one-time preparation from the work repeated for each target.

**F08 · Prepare once.** Add an optional **Prepare for Trans-LoRA** choice to source SFT. While authorised task data is available, select and retain a small set of representative input/output demonstrations. The paper uses five. Record their permitted use. Train a separate discriminator to distinguish real task inputs from synthetic inputs generated using the source model. Retain its base, weights, task definition, validation evidence, input format, filtering rule and versioned seed set as a reusable transfer kit. Report preparation cost separately. Failure here leaves a valid source SFT adapter usable.

Allow preparation later if the required task inputs are still available, or import a compatible kit. Verify the task association and discriminator independently of the source adapter. If only the source adapter and a handful of examples exist, report the missing trained discriminator. An unfiltered synthetic training run must not be labelled Trans-LoRA.

**F09 · Transfer to a target.**

1. **Generate.** Use the target model by default, or an explicitly selected instruction-following generator. Generate candidate task inputs from the seed demonstrations. Freeze the generator, template, seed, decoding settings, desired accepted count and generation budget.
2. **Filter.** Apply the task discriminator to candidate inputs. The reference rule accepts an input when the discriminator favours membership in the task dataset over non-membership. Record the decision rule, scores, duplicates, exclusions, acceptance rate and remaining budget. Remove benchmark and validation overlap before training. If the quota is unmet at the budget limit, pause and show the shortfall.
3. **Label.** Run the source base with its verified source adapter as the teacher on accepted inputs. Use teacher completions as the supervision. Preserve the logical inputs across tokenizer changes. Track failed, invalid and truncated completions separately and exclude unusable pairs.
4. **Train.** Freeze the accepted input and teacher-output pairs as a derived dataset. Render them with the target tokenizer and template, then train a fresh target adapter using the existing SFT workflow. Record both Trans-LoRA as the production method and SFT as its training step.
5. **Register.** Link the selected target checkpoint to the source teacher, kit, generation and filtering records, derived dataset and target configuration. Display each stage’s time, tokens, cost and sample counts.

The generator, discriminator and teacher are explicit job inputs. They can run sequentially on a single worker so several models need not fit in memory together. Enforce data-destination permissions before sending demonstrations, synthetic inputs or teacher outputs to a remote service. Apply separate retention controls to each.

### 4.7 Shared output and recovery rules

Every method yields a distinct target-bound adapter version. Record production method separately from adapter format, training precision and acquisition origin. A specialist may have several candidates for the same target. Let the operator compare them or explicitly select a preferred version. A new transfer never replaces the existing selection automatically.

Recover from the last verified stage when its inputs and settings still match. Cross-LoRA may reuse completed projection units. Trans-LoRA may reuse accepted examples or teacher outputs. Invalidate only the affected stage and its dependants. Show which work must be repeated before retrying. A projection has no optimiser checkpoint. Apply the training resume rules in section 9 only to stages that train parameters.

## 5. Workloads and scoring

### 5.1 Workload editor

Workloads has a dedicated curation screen. Keep editable drafts, immutable versions and the active version of each series distinct. Operators can search, tag, reorder cases, inspect changes, duplicate, archive, restore and exchange versioned workloads as JSON. Resolve new selections to active versions and preserve the previous versions for frozen experiments. See §13.9.5.

A workload version freezes case inventory, fixtures, input contract, expected results or tests, metadata, allowed tools and case limits. A runner executes it, a scoring rule evaluates it and a protocol controls measurement. These are separate selections. The same code repair cases can be scored for correctness and latency without changing the inputs.

| Mode | User supplies | Validation |
|---|---|---|
| Standard | Registered benchmark, pinned release, task/subset, official split, options, case selection and runner | Verify dataset availability, dependencies, licences and expected case count. Label modified runs as variants. |
| Custom prompt | JSONL or mapped dataset, stable case ID, messages or prompt, optional expected output and tags | Validate unique IDs, types, template, token bounds and references |
| Custom agent | Initial workspace snapshot, instructions, tool allowlist, budgets, reset rule, tests and success conditions | Restore a disposable fixture, isolate hidden tests, verify reset and determine pass/fail independently |
| Performance | Recorded or generated prompts, token lengths, concurrency, arrival pattern, cache policy, warm-ups and duration or request count | Verify actual token lengths and record achieved load, timing coverage and failures |

Proposed initial standard connector: a pinned HumanEval-compatible implementation with isolated execution. Initial custom fixtures: classification by expected label, a coding fix verified by tests and a prompt-length performance sweep. A schema-only dry-run lists cases and expected work. A separate smoke run executes a small explicit subset and never appears as a full benchmark.

A custom classification case might have identifier **support-017**, a customer message as input, the reference label **returns**, tags for language and topic, a maximum response of 32 tokens and a time limit. The scorer determines whether to accept case or whitespace variations. The reference label is private.

For agent tasks capture each turn, request, tool call, result, patch, terminal state and elapsed time subject to retention rules. Never expose private reference answers to the system under test.

### 5.2 Scoring rules

**W01.** A versioned rule declares its scorer, metrics, units, valid ranges, aggregation, missing-value policy, failure treatment and any judge profile. Support exact match, normalised match, test pass, label accuracy, numeric tolerance, tool-schema validity and a structured rubric judge. Require the scorer to declare which data it needs before a run.

**W02.** A judge receives only permitted case context, reference and captured output. Freeze rubric, model identifier, settings, order randomisation and retry policy. Record actual model where exposed, score, rationale and usage. Mark unpinned hosted judges as variable. Judge refusal or service failure is a scoring error. Never replace a missing output with a training example.

**W03.** Retain original generation and scoring independently. A score pass references one inference attempt and one scoring attempt. Changing a rubric creates a separate pass over retained outputs. Preserve the primary pass, allow a secondary comparison with identical rule versions, and prevent double counting. Report when output retention prevents re-scoring.

## 6. Experiment designer and execution

### 6.1 Matrix editor

**E01 · Select axes.** Offer multi-select lists and saved filters for base builds, adapter selections, engines, harnesses including direct mode, engine presets, harness presets, generation presets, runners and their presets, workload versions, scoring rules, measurement protocols and worker snapshots. Support ordered, weighted adapter sets where supported. Distinguish comparing A and B separately from composing A+B, switching A then B and concurrent sessions using A and B.

**E02 · Combine.** Offer Cartesian expansion, paired lists, per-base specialist resolution and explicit include/exclude rows. Reject unequal paired lists. Allow overrides on one row without editing shared presets. Preserve the selector expression as well as its resolved members. A later catalogue change cannot alter a frozen experiment. Resolve by specialist, target and production method. Where several candidates match, require an explicit version or a recorded selection rule. Only adapters already bound to the selected target enter a trial. Incompatible original adapters can be sent to the Factory for a separate transfer preview.

**E03 · Preview.** Compute counts before materialising large products. Show theoretical cells, duplicate eliminations, eligible cells, missing dependencies, blocked cells by reason, controls, repetitions, estimated requests, disk and memory needs. Let the operator inspect and export rejected combinations. Apply a configurable job budget before enqueueing. A changing number of agent turns makes request count an estimate.

**E04 · Check.** For each candidate validate the following in order.

1. Verify files, access, hashes, available worker and platform-specific installations.
2. Check exact base lineage, tokenizer, target modules and dimensions, adapter encoding, rank and engine support. A converted quantisation linked to the same base may pass after a probe. If lineage is unknown, request an explicit test and label the result experimental. Known mismatches remain excluded.
3. Check endpoint protocol, templates, context, tools, streaming, harness and runner compatibility, scoring prerequisites, permitted isolation and estimated memory.
4. Probe unverified capabilities on the exact combination. Distinguish unsupported, unknown and temporarily unavailable. Store evidence and remediation. Do not silently fall back to base-only, a different quantisation or another backend.
5. Check data overlap and the selected comparison policy. Freeze the visible inclusion, exclusion and audit decisions.

**E05 · Freeze and launch.** Hash a canonical manifest of resolved inputs, executable versions, effective presets, fixtures, seeds and measurement rules. Exclude labels and transient paths from semantic fingerprints. Create a condition for each distinct tuple excluding adapter selection, repetition and seed. Within a condition create at most one base-only control and one cell per distinct adapter selection. Default to matched controls for adapter experiments. Allow absolute-only runs. Preserve ineligible cells with reasons and no executable trials.

### 6.2 Worked example

Two bases each have their own code repair adapter. Test two engines, direct inference and one coding harness, two generation presets and one workload. Assume all are compatible and use one machine.

| Calculation | Count |
|---|---:|
| Conditions = 2 bases × 2 engines × 2 harness choices × 2 presets | 16 |
| Cells = 16 × (base only + matching specialist) | 32 |
| Trials = 32 × 3 repetitions | 96 |
| Measured case executions at 50 cases per trial, one sample per case | 4,800 |
| Matched trial pairs before failures | 48 |

If one engine cannot load the adapter on one base, four adapted cells are excluded. With controls retained, 28 cells and 84 trials remain, including 36 matched pairs. Show the four exclusions. No exclusion counts as a zero score.

### 6.3 Trial protocol

- **Order.** Use a recorded seed schedule shared across cells in the same condition. Randomise or interleave control and candidate within each repetition. Record the planned and actual order. If a backend ignores seeds, flag this. A retry is a further attempt of the same trial.
- **Isolation.** Reserve the selected resources. Restore the declared initial workspace and session. Start the engine and harness with explicit configs. Record actual executable hashes, settings, context, tokenizer, template, endpoint mapping and device placement. A changed effective condition requires a new plan or an invalid result.
- **Adapter verification.** Record active adapter identity and scale. Verify activation by an engine acknowledgement or an independent functional probe. For switching run a base, A, B, A, base sequence with repeated prefixes and compare against isolated references. For concurrent tests interleave tagged sessions. Track wrong-adapter responses, cache contamination and switch overhead. Suppress scored comparisons on failed isolation.
- **Measurement.** Separate startup, model load, adapter load, warm-up and measured cases. Define whether a cold run clears session, KV cache, engine process or filesystem cache. Record what actually reset. A warm run declares prefix priming and how many tokens were reused. Capture concurrency, timeouts and requested versus observed generation settings.
- **Finish.** Store outputs and traces, finalise case states and run the scorer. Release resources on success, cancellation or failure. Publish coverage separately from scores. Mark a trial complete when every expected case has an explicit outcome and required evidence is committed.

For switch and parallel protocols the base control replays the same request schedule without adapters. An adapter-specific metric such as switch time can legitimately lack a baseline. For comparing engines or harnesses use a different pairing key that drops only the factor deliberately varied. Label any additional differences as confounders.

### 6.4 Compare production methods

For each target build and workload, offer a matched comparison of the unadapted target, direct SFT on that target where data is available, Cross-LoRA and Trans-LoRA. Treat the production method as a property of the candidate adapter so all three can share one target control. Hold engine, harness, settings, machine, cases, repetitions, inference seeds and scorer constant. Record method-specific production costs outside inference timings.

For example, one target with all three candidates and three repetitions requires 12 trials per condition. If the original dataset is unavailable but a valid transfer kit exists, the two transfers plus the control require nine. Show the unavailable SFT reference explicitly. If the source model is also evaluated, pair its original adapter with its own unadapted source. Show that pair separately because changing the base changes the comparison.

## 7. Metrics and dashboard

### 7.1 Metric definitions

Every metric has a revision, unit, direction, measurement boundary and aggregation rule. Store raw counts and elapsed intervals alongside ratios when available. Use a monotonic clock for intervals. Record UTC wall time for cross-process ordering. Keep worker, engine and client timings distinct.

| Metric | Required definition |
|---|---|
| Task success | Passed cases divided by expected scored cases under the frozen failure policy. Model timeouts and invalid answers count as failures by default. Infrastructure failures make coverage incomplete. |
| Pass@k | For n samples with c correct and n ≥ k, use `1 − C(n−c,k)/C(n,k)` per case, with zero combinations if n−c < k. Average over eligible cases. Never substitute best-of-k. |
| TTFT | Client dispatch to first generated token in ms. Distinguish first byte, first visible content and reasoning tokens. Unobservable for non-streaming clients without equivalent instrumentation. |
| Prefill throughput | Newly processed input tokens / measured prefill seconds. Record total and cached input tokens separately. Do not derive prefill from TTFT alone. |
| Decode throughput | For client timing use `(output tokens − 1) / seconds from first to last token` when measurable. Engine-reported decode throughput has a separate metric ID. |
| Aggregate throughput | Total measured output tokens divided by the shared measurement window in seconds, including concurrency. Do not sum per-request rates. |
| End-to-end latency | Request dispatch to completion, and separately task start to terminal result including tools and retries. Report median, p95 and count. |
| Resources | Peak process footprint, peak GPU allocation, unified memory, sampling interval and source. Never add overlapping memory measures. |
| Agent behaviour | Task completion, valid calls / attempted calls, tool errors, turns, timeouts, loop exits and generated tokens per successful task |
| Adapter behaviour | Attach and switch latency, wrong-adapter rate, cache reuse and isolation failures. When available, accepted draft tokens / proposed draft tokens. |
| Cost | Actual billed amounts or versioned rate estimates with currency, source and coverage. Subscription usage without attribution remains unknown. |

Report missing values with reasons. Preserve warm-up traces and keep them out of measured aggregates. A worker crash is distinct from a model failing a task. Default comparisons require complete expected coverage, matching scoring methods and no known contamination. Present unknown training overlap with a visible label and an audited-only filter.

### 7.2 Explore results

**R01 · Filter.** Combine dimensions with AND, selections within a dimension with OR, explicit exclusions and an unknown bucket. Expose model family, version, build, precision, quantisation, adapter, rank, scale, adapter type, production method, source adapter, source and target bases, transfer preset, discriminator, origin, specialist, training mix, dataset version, trainer, engine, harness, runner, presets, context, cache state, worker, workload, case tags, scorer, date, status and coverage. Support numeric ranges and per-field search. For multi-adapter or multi-dataset filters support any/all matching. Use membership tests to prevent duplicate facts.

**R02 · Compare.** Choose row, column, facet and metric. Provide a sortable table, heat map, quality-versus-throughput scatter plot and per-case difference view. Pin a baseline. Compare one variable at a time by default. Highlight changed axes and show why unmatched rows are excluded. Do not rank different workloads or incompatible metric revisions together by default. Support an explicitly weighted composite with a displayed formula and missing-data policy.

**R03 · Calculate.** Match by condition, repetition, seed and metric revision. For case differences also match case ID and sample. Show raw difference `candidate − control` and a direction-aware improvement. A score rising from 0.68 to 0.74 gains 6 percentage points. TTFT falling from 500 to 400 ms improves by 100 ms. A zero baseline gives no relative percentage. Compute uncertainty over matched pairs when enough observations exist, state method and sample size, and distinguish per-case from per-repeat variability. Never average percentiles or mix retries into sample counts.

**R04 · Investigate.** Drill from a cell to trials, cases, requests, generated answers, reference results, tool timelines, resource charts and configuration diffs. List fixed cases, regressions and unchanged outcomes. Link a result to the original adapter, checkpoint and prepared data where known. Offer “clone with changes” without editing history.

**R05 · Save and export.** Persist view filters, dimensions, comparison policy, sort and chart. Distinguish a live saved query from a frozen report. Export filtered facts as CSV and a replay manifest with exact IDs, hashes, units, selection, exclusions and metric definitions as JSON. Raw prompts and outputs are opt-in. Protect private data and credential references.

**R06 · Compare transfer outcomes.** Show each candidate’s absolute quality and improvement over the same target control. Where available, also report its paired gap to direct target SFT. Keep source-side gains separate. Show regressions, missing controls and unknown training overlap. Require an independent held-out workload for quality claims. A successful projection or a high synthetic acceptance rate alone cannot establish transfer quality.

Use a separate cost view for preparation, transfer and inference. Show one-time kit or alignment preparation, per-target elapsed time, peak memory, token use and known charges. Show projected module coverage for Cross-LoRA and generated, accepted, teacher-labelled and trained sample counts for Trans-LoRA. Count shared work once in batch totals. Distinguish a stage that does not apply from a missing observation.

## 8. Publication

**P01 · Prepare.** Select an adapter build, Hub connection, destination repository, branch and visibility. Default new repositories to private. Prepare a candidate bundle with adapter weights, configuration, required tokenizer changes and a model card. Identify the target base as the loading base. State the production method, permitted source adapter and source base references, recipe summary, synthetic data use, selected benchmark conditions, denominators and limitations. Check the source adapter’s redistribution terms. Exclude transfer kits, seed examples, discriminator weights, teacher outputs and alignment caches from the default bundle. Flag unknown rights or missing lineage. Omit private paths, secrets, datasets, raw traces and full base weights by default.

**P02 · Review.** Show exact changed files, sizes, hashes, existing remote head, licence and visibility. Require an explicit publish action tied to the reviewed bundle digest, destination and expected head. Any change invalidates the preview. Changing an existing repository’s visibility is a separate action. Discovery, training completion and a high score cannot initiate a push.

**P03 · Commit.** Check permissions and remote state. For an existing branch use a conditional commit against the expected head. On conflict refresh the diff. For a new repository verify creation and visibility before uploading. If the response is lost, check the remote commit and file manifest before retrying. Record returned commit, URL, actor and time. A failed upload preserves the local candidate. Re-publishing creates a new record.

## 9. Jobs, permissions and recovery

### 9.1 Execution states

| Record | Transitions and operator behaviour |
|---|---|
| Job | Queued → running → succeeded, failed or cancelled. Blocked jobs show missing dependencies or resources and can return to queued. A failed job may be retried with the same frozen inputs. |
| Attempt | Running → succeeded, failed, cancelled or lost. Retain attempt number, effective config, machine, log and timestamps. At most one live and one successful attempt per job. |
| Experiment | Draft → frozen → running ⇄ paused → complete or cancelled. Pause prevents new dispatch, active trials drain. Complete may include failures and exclusions. Clone to alter frozen inputs. |
| Cell | Pending or unknown → eligible or excluded during planning. Preserve the final decision with its reason. Changed evidence after freezing requires revalidation and a new revision if eligibility changes. |
| Replica | Partial → verified, corrupt, missing or evicted. Only a verified replica with the expected digest satisfies a dependency. |

**J01 · Idempotency.** Repeating a command with the same actor, operation, request key and body returns the existing result. Reusing the key with a different body returns a conflict. Deliberate repetitions have distinct job IDs. Reject dependency cycles and prevent concurrent claims. Record the initiator and parent activity.

**J02 · Reservation.** Dispatch only to an eligible worker. Lease CPU, memory, accelerators, disk, ports and input replicas. Exclusive accelerator use is the default for performance trials. Allow shared runs only under a labelled protocol. Support per-worker concurrency and transfer limits. Report pending reasons and queue age.

**J03 · Recovery.** Persist progress as events and reconcile on restart. Heartbeat expiry marks a worker unavailable. Fence a lost attempt before reassignment so late output cannot overwrite a replacement. Retry transient failures with bounded backoff. Validation, unsupported features and insufficient memory require a corrected plan or resources. Never silently lower context length, batch size or quantisation.

**J04 · Resume.** Exact training resume requires compatible optimiser, scheduler, sampler, RNG and model state. If unavailable, offer a new warm-start job labelled accordingly. Restart an interrupted benchmark repetition from its prescribed initial state. A scoring failure retries scoring alone. Cancellation stops child processes, releases leases and marks incomplete data. Partial files must never masquerade as completed artifacts.

### 9.2 Permissions and lifecycle

Use a local owner by default. Bind the service to loopback unless remote access is enabled. Give MCP and workers distinct identities. Scope access to read, run, manage installations, manage connections, publish and delete. A worker can retrieve assigned inputs and submit assigned results. Expose only credential references to the scheduler. Inject secrets into the process that requires them and redact them from logs.

Define allowed data destinations separately for metadata, training data, generated output and external judges. Show the material leaving the worker before enabling a new remote flow. Keep discovery metadata and generated instructions separate from executable policy. Require isolation for generated code and use disposable workspaces with declared network policy.

Retain run manifests, hashes, summary results and lineage independently of caches. Show storage by class. Allow configurable cleanup for logs, raw generations, intermediate checkpoints and retired installations. Before deletion show lost replay or re-scoring capability. Archive referenced entities instead of cascading deletion. Back up metadata and managed irreplaceable outputs together. A restore reconciles missing replicas and in-flight jobs before dispatch.

## 10. Application services and MCP

### 10.1 Shared commands

Use one application service for web forms, scheduled actions and MCP. No MCP-only state or prompt interpreter. Read operations support pagination and stable sorting. Long mutations return a job or batch identifier immediately. The UI follows events by stream with cursor-based reconnect and polling fallback.

### 10.2 Functional MCP surface

Each operation has typed inputs, structured results, required permissions and explicit failure reasons. The names below refer to user capabilities. The wire format and endpoint naming are implementation decisions.

| Capability | Client supplies | Client receives |
|---|---|---|
| Browse catalogue and lineage | Kind, filters, version or asset reference | Matches, source revisions, available builds, copies and dependent uses |
| Manage discovery | Watch definition, run request or finding decision | Schedule, scan status, evidence and review outcome |
| Acquire assets | Repository or registered local input, revision, file selection, worker, transfer options | Resolved contents, resource preview, job and verified assets |
| Manage contributors | ID, display name, image, enabled state, local assignment | Profile, linked machines and separate training and benchmarking totals |
| Enrol a device | Worker identity and name, operator review code and contributor decision | Short-lived pending request, then a revocable credential on the approved worker |
| Dispatch remotely | Operation, parameters, worker choice, resource requirements, transfer review digest | Resolved machine, input inventory, reasons for rejection, attempt, progress, verified returned artifacts and trial data |
| Inspect workers and components | Worker, role and release selections | Hardware snapshots, installations, verification evidence and constraints |
| Plan and install | Component release, platform, recipe and explicit execution choice | Proposed steps, review status, build job, installation and probes |
| Prepare data | Dataset version, mappings, transforms, split and sampling policy | Preview, diagnostics, prepared slices and mixture |
| Define a specialist | Objective, method-specific recipes and output naming policy | Versioned specialist definition |
| Train | Specialist and base selections, trainer, variations and seeds | Eligible combinations, blocked rows, batch, progress and checkpoint choices |
| Prepare Trans-LoRA | Source task, authorised inputs, demonstrations and discriminator settings, or an existing kit | Preparation preview, job, kit revision and readiness evidence |
| Plan and run transfers | Source adapter, target builds, method, preset, optional kit, budgets and worker | Eligibility, missing inputs, resource estimates, frozen plan, stage progress and target adapters |
| Inspect transfer lineage | Target adapter or transfer reference | Source and target revisions, mapping or synthetic data evidence, costs and matched comparisons |
| Manage workloads | Case definitions, fixtures, selection, runner and scoring rules | Validated versions and expected case counts |
| Plan and run experiments | Matrix selections, exclusions, measurement rules and seeds | Preview, frozen revision, job references, status and exclusions |
| Manage work | Job or experiment reference and action | Status, progress, logs, cancellation, pause or retry decision |
| Analyse results | Filters, comparison dimensions, metrics, baseline or retained outputs | Facts, deltas, coverage, exports or a new scoring pass |
| Publish | Reviewed candidate, exact destination and explicit authority | Proposed changes, outcome and remote revision |

### 10.3 Interaction rules

- Read-only clients can explore catalogues, manifests, job summaries and permitted results. Grant state-changing capabilities separately. A client can list supported actions before submitting a request.
- Preview operations cannot launch work. For consequential changes return a stable reference to the reviewed selections. Reject a stale reference with a list of changed inputs. Repeated submissions of the same request return the same operation.
- Long operations support progress retrieval and cancellation. Disconnecting does not cancel work. An MCP-created job appears immediately in the web queue and can be managed there.
- Never expose raw credentials or a general shell through these operations. Use registered assets and permitted locations. Apply the same data-sharing restrictions and publication decision as in the UI.
- Distinguish missing input, invalid combination, missing permission, changed state, unavailable resources and execution failure. Identify the affected field or item, preserved work, retry eligibility and suggested remedy.

## 11. Metadata dictionary

The dictionary defines **what the application needs to know** about each object. A row describes one concept. Implementations may group related concepts or generate them on demand. A reference means a link to another object. It does not prescribe how the link is stored.

### 11.1 Common conventions

| Applies to | Shared metadata |
|---|---|
| All managed objects | Stable identity, display name where useful, creation time, origin and responsible actor |
| Discoverable assets | Description, owner or author, tags, domains, languages, source links, access conditions, licence, review status and evidence |
| Reusable definitions | Revision, previous revision, change summary, author, lifecycle state and effective settings |
| Content | Content fingerprint, manifest, byte size, creation or observation time and provenance |
| Observations | Reported value, unit, source, observation time, scope and uncertainty or reason unavailable |
| Actions | Initiator, channel, request time, input references, outcome, warnings and links to outputs |

Record declared, inferred and verified properties separately. For example, an adapter can declare a base name while its exact training revision remains unknown. Distinguish unknown, unavailable, unsupported and inapplicable. Preserve the historical versions used by completed work. Editing a description does not change the identity of the underlying content.

### 11.2 Discovery, access and content

| Entity | Distinct metadata | Relationships |
|---|---|---|
| Connection | Provider, endpoint or supported subscription, account alias, credential reference, limits and availability | Can serve several profiles or transfers |
| Agent profile | Purpose, model selection, instructions, permitted actions, inference settings and usage budget | Uses one connection per revision |
| Watch | Schedule, time zone, asset types, filters, lookback, cursor and enabled state | May select a reviewer and Hub account |
| Scan | Trigger, interval covered, effective query, pages, completion and counts | One watch can produce many scans |
| Finding | Candidate type, matching evidence, novelty, subpath, classification and disposition | Links a scan to a source revision |
| Review | Reviewer, evidence, inferred attributes, confidence, rationale, usage and decision | A finding or recipe can receive multiple reviews |
| Source | Provider, repository type, owner and name, or registered local origin | Has one or more observed revisions |
| Source revision | Requested reference where relevant, resolved commit or local snapshot fingerprint, observed metadata | Can supply several assets or builds |
| Artifact | File inventory, relative paths, content hashes, size, origin and production method | Can have multiple sources, uses and physical copies |
| Replica | Worker, storage location, cache type, availability, integrity and last verification | One physical copy of one artifact |
| Acquisition | Requested source, file selection, target, transfer mode, high-performance choice and progress | Produces verified replicas and catalogue entries |

### 11.3 Assets and training

| Entity | Distinct metadata | Relationships |
|---|---|---|
| Model | Family, name, publisher, intended uses and modalities | Groups model versions |
| Model version | Architecture, parameters, context, tensor layout, tokenizer, template and parent lineage | Represents one learned checkpoint with potentially many builds |
| Model build | Encoding, precision, quantisation, shard inventory, conversion provenance and size | A loadable representation of one model version |
| Tokenizer and chat template | Vocabulary version, special tokens, formatting rules, role and tool support | Versioned resources shared by preparation, training and inference |
| Adapter family | Name, task, domain and declared capabilities | Groups imported or trained adapter versions |
| Adapter version | Adapter type, production method, origin, declared and resolved loading base, rank, alpha, targets and extra modules | Links to a training checkpoint, a projection result or an external source and may have several builds |
| Adapter build | Format, precision, weights, configuration, conversion method and required extra files | One consumable encoding of one adapter version |
| Dataset | Name, domain, ownership, source and intended use | Groups dataset versions |
| Dataset version | Contents, schema, subsets, splits, counts, provenance and usage rights | Supplies prepared slices |
| Prepared slice | Selected rows, filters, mappings, transformations, seed, exclusions, grouping and row identities | Derived from one dataset version |
| Data mix | Named revision, sampling strategy, draw budget, replacement and shuffle policy | Combines one or more prepared slices |
| Mix membership | Role, weight and effective sample count | Links one slice to one mix |
| Configuration set | Purpose, compatible component versions, typed settings, units, defaults and overrides | Reusable across compatible jobs and conditions |
| Specialist | Objective, supported production recipes, selection policy and evaluation preferences | One task can have multiple methods and target adapters |
| Training batch | Selection criteria, resolved combinations, resource policy, exclusions and totals | Groups training jobs |
| Training job | Base build, specialist revision, trainer installation, effective configuration, seed and resume point | Produces training observations and checkpoints |
| Training observation | Step, epoch, timestamp, loss, resource use and other reported metrics | Belongs to one training attempt |
| Checkpoint | Step, validation evidence, selection status, exported deltas and available resume state | May provide an adapter version, resumable state or both |

#### Transfer metadata

| Entity | Distinct metadata | Relationships |
|---|---|---|
| Production recipe | Method, revision, input requirements, connector, effective options and resource limits | A specialist can retain separate direct SFT and transfer recipes |
| Transfer batch | Requested source and target selections, methods, resolved combinations, exclusions and shared work | Groups transfer runs and optional direct SFT references |
| Transfer run | Source adapter build, source base, target build, method, recipe, frozen settings, eligibility and outcome | Links a source to a new target version through one or more stage jobs |
| Transfer stage | Role, input and output identities, dependencies, reuse status, elapsed time, resources, cost and failure | Uses existing job and attempt records |
| Cross-LoRA mapping | Source and target tensor pairs, dimensions, module coverage, precision, ranks, scale, alignment settings and diagnostic results | Connects a projection to exact base weights, reusable decompositions and exported update |
| Trans-LoRA kit | Task, approved demonstrations, discriminator base and weights, preparation lineage, input format, filter rule and permissions | Reusable across supported target transfers for that task |
| Synthetic dataset revision | Generator, prompt version, decoding settings, sampling seed, budget, filter decisions, rejection reasons, teacher identity and accepted-pair manifest | Links a kit and teacher to prepared slices for target training |

Keep source training data, discriminator preparation data, seed demonstrations, synthetic examples and evaluation cases distinguishable. Carry unknown provenance forward. A format conversion preserves the production method. A subsequent transfer adds a new lineage link and must not create a cycle.

### 11.4 Software and execution

| Entity | Distinct metadata | Relationships |
|---|---|---|
| Release candidate | Output kind, immutable identity, submitter, contributor, worker, attempt, status and review evidence | Approval makes an adapter or benchmark trial available for ordinary use |
| Campaign | Owner, revision, input selections, budget, branches, dependencies, submission digest and state | Groups multiple local training or benchmark jobs and their approval dependencies |
| User | Stable ID, role, display name, optional profile image and enabled state | Owns any number of approved workers and can receive local credit |
| Device grant | Worker identity, machine name, code verifiers, request, expiry, polling state and approval decision | The owner approves one contributor for one enrolment |
| Worker credential | Identity, credential verifier, contributor, issue and revocation times | Grants worker operations only. Re-enrolment creates a new binding |
| Contribution | Immutable contributor, worker, completion identity, training or benchmarking category and time | The sum of distinct accepted completions gives the two profile totals |
| Remote assignment | Named worker, machine snapshot, operation, parameters, resource constraints, input manifests, contributor and lease | Has one reviewed payload and one or more numbered attempts |
| Worker | Machine name, reachability, supported isolation, live capacity and heartbeat | Hosts installations, copies and attempts |
| Machine snapshot | OS, architecture, processors, accelerator identities, memory topology, drivers and runtime | Many attempts can share the same snapshot |
| Software component | Name, project, role and supported interfaces | Roles include trainer, engine, harness, runner, scorer, converter and transfer projector |
| Component release | Version, immutable source revision, package or binary identity and release notes | One release can be installed in multiple environments |
| Installation recipe | Platform, dependencies, steps, access requirements, verification criteria and source evidence | Targets a release and platform |
| Cleanroom installation | Worker, isolation level, build settings, dependency inventory, executable identity and readiness | Realises one recipe revision |
| Capability observation | Exact combination tested, feature, supported limits, outcome, evidence and date | Qualifies use of an installation with specific inputs |
| Job | Kind, initiator, request identity, state, priority, dependencies and frozen inputs | One logical operation can require multiple attempts |
| Attempt | Sequence, worker snapshot, actual settings, start and end, logs, result and failure | One execution of one job |
| Resource reservation | Resource, amount, holder, start, expiry and release | Protects a worker resource or replica during use |
| Event | Time, actor, subject, change, reason and detail | Provides job history and audit history |
| Access policy | Identity, permitted operations, resource scope, data destinations and limits | Applies to users, workers, agents and MCP clients |

### 11.5 Experiments, evaluation and delivery

| Entity | Distinct metadata | Relationships |
|---|---|---|
| Workload | Name, standard or custom origin, task type and domain | Groups workload versions |
| Workload version | Case inventory, benchmark release, fixtures, input contract, selection and restrictions | Can be reused across experiments |
| Case | Stable key, input, private reference, tags, workspace fixture and limits | One version contains many cases |
| Scoring rule | Implementation, rubric, judge profile if used, failure policy, reductions and metric definitions | Can score many compatible outputs |
| Metric definition | Name, revision, meaning, unit, direction, valid range and aggregation | Defines how measurement values are interpreted |
| Measurement protocol | Load pattern, reset, concurrency, warm-up, timing boundaries, repetitions and seed policy | A specialised configuration set |
| Adapter selection | Mode, ordered members, build references, scales and routing rules | Absence denotes the base-only control |
| Experiment | Question, selectors, resolved manifest, revision, comparison policy, owner and state | Contains conditions and exclusions |
| Condition | Base build, runtime selections, worker snapshot, effective configurations, workload, scoring rule and protocol | Shared by control and candidate cells |
| Cell | Adapter choice, eligibility, reason and supporting evidence | One selection per condition, zero or more trials |
| Trial | Repetition, seed, execution order and job reference | One planned measurement, possibly retried |
| Case result | Case, sample, phase, terminal state, output, trace and error | One trial attempt produces many case results |
| Inference request | Sequence, active adapter, timing, tokens, cache, generation settings and stop reason | A case can involve many requests |
| Tool event | Tool name, call identity, redacted arguments, outcome, duration and retry | Part of a harness session within a case |
| Trial audit | Expected and observed coverage, data overlap, adherence to protocol and exclusions | Determines eligibility for a comparison |
| Score pass | Output references, rule revision, scorer execution, time and primary or secondary designation | One generation can be scored repeatedly |
| Measurement | Metric revision, scope, value, numerator, denominator, observation source and missing reason | Belongs to a score pass at case or trial level |
| Saved view | Owner, filters, dimensions, metrics, ordering, chart and baseline | Reusable query over results |
| Export | Snapshot time, selections, format, included evidence and redaction policy | Captures a specific result set |
| Publication | Candidate build, bundle manifest, destination, visibility, reviewed changes, actor, remote revision and outcome | One build can have many publication records |

### 11.6 Questions the metadata must answer

- Which method, base weights, source adapter, settings and data or projection records produced this adapter?
- Can this adapter be loaded by this installed engine on this worker, and what evidence supports the answer?
- Which cases did this adapter fix or break relative to the same base without it?
- Did a changed score come from new generated outputs, a different judge or a revised scoring rule?
- Which local copies can be removed, what would become unrecoverable and which exact files were published?

## 12. Acceptance and delivery

### 12.1 Proposed acceptance criteria

These are requirements for the future application. They describe observable outcomes for product acceptance.

| ID | Scenario | Expected behaviour |
|---|---|---|
| A01 | All LLM profiles disabled | Manual discovery, recipe selection, acquisition, training, deterministic scoring and reporting remain usable. |
| A02 | Two overlapping watches find the same revision | The inbox shows one candidate with both sources of discovery. A later revision appears separately. |
| A03 | A reviewer reaches its subscription limit | The scan retains all findings. The UI shows a review failure and incurs no automatic fallback charge. |
| A04 | A changed branch or local file appears after planning | The original content remains pinned or the job reports unavailable input. |
| A05 | A high-performance download runs alongside a normal download | Each retains its own setting. A partial download cannot satisfy a training dependency. |
| A06 | An installation fails its verification | Logs and recipe remain available. Existing installations remain usable. |
| A07 | A specialist is selected for two compatible bases | The preview shows two jobs with independent outputs and shared training intent. |
| A08 | An imported adapter has incomplete lineage | The declared base is preserved, unknowns are visible and unsupported combinations are explained. |
| A09 | Training stops after a checkpoint | The operator can distinguish exact resume, warm start and restart before choosing. |
| A10 | Training and evaluation examples overlap | Affected cases are identified where possible and contaminated results are excluded from the default comparison. |
| A11 | A matrix contains an unsupported combination | The preview counts and explains exclusions. Valid combinations can proceed. |
| A12 | A trial fails once and later succeeds | Progress shows one planned trial, two attempts and one eligible outcome. |
| A13 | A warm-up is fast and one measured case times out | Warm-up is excluded. The timeout appears in the denominator according to the frozen policy. |
| A14 | A second judge evaluates retained outputs | Both score passes remain available without another generation run. |
| A15 | A user selects several training datasets in a dashboard filter | Matching adapters are included once per fact, independent of the number of matching datasets. |
| A16 | A client launches a job over MCP and disconnects | The same job remains visible and controllable in the web application. |
| A17 | An adapter fails a runtime isolation probe | The affected results are clearly invalidated with the underlying evidence. |
| A18 | A destination changes after publication review | Submission stops for a refreshed comparison. No unreviewed overwrite occurs. |
| A19 | Start a new specialist | Direct SFT is selected. Choosing a transfer method replaces irrelevant fields with its prerequisites. |
| A20 | Cross-LoRA has both base weights and a supported mapping but no dataset | The plan requires no task data or optimiser. The output points to the target and preserves source lineage. |
| A21 | A source tensor lacks a supported mapping | Preview identifies the tensor and blocks the affected transfer without silently dropping it. |
| A22 | Trans-LoRA has a source adapter and demonstrations but no trained discriminator | The operator sees how to import or prepare the missing discriminator. No unfiltered fallback runs. |
| A23 | Transfer a source to two targets after the original data was removed | A retained, authorised kit supports both transfers with a runnable teacher. Preparation is counted once. |
| A24 | Synthetic generation reaches its budget early | The job reports the shortfall. A retry with the same inputs can reuse verified outputs. |
| A25 | Compare all three candidates on one target | Each candidate uses the same target control per repetition. The separate source reference cannot act as that control. |
| A26 | Inspect or publish a transfer made through MCP | The web UI shows the same target, method and lineage. Publication excludes private transfer inputs by default. |
| A27 | An operator runs a lightweight centre with two workers | Both report hardware, software and available resources independently. A requested accelerator remains pinned or produces an explicit rejection. |
| A28 | A headless worker checks in | The operator approves its single-use code for an enabled user. Expiry, denial, replay and revocation prevent access. Worker credentials cannot open owner or MCP routes on the worker listener. |
| A29 | A contributor supplies a training run, a projection and one matched benchmark pair | The profile shows one training contribution and two benchmarking contributions. Retries, duplicate deliveries, warm-ups and the projection add no extra credit. |
| A30 | A remote execution needs private inputs | The centre previews all material and the chosen worker. Only approval permits staging. Changed content, expired leases, cancellation and cross-worker results cannot commit. |
| A31 | Remote machines train and serve adapters | The centre receives verified outputs from all three production methods, supported recovery material, progress and measured trials. Both managed engines can run beside their input replicas without exposing an inference port externally. |
| A32 | An operator edits, exports and archives a benchmark workload | A new experiment offers current active versions. A frozen experiment retains its prior case set, order, scoring inputs and provenance. |
| A33 | An operator downloads a release | Independently installable server and worker packages have matching versions and checksums. A headless client can check in and perform work without installing the browser stack. |
| A34 | Two users own different workers | Each can assign training and benchmarking only to their own active workers. Direct or indirect use of the main node by a regular user is denied. |
| A35 | A new adapter and measured trials finish | Only their submitter and administrators can inspect the candidates. Shared discovery, direct lookup, comparisons and export respect approval. Rejections retain evidence. |
| A36 | An administrator bulk-enters jobs | Both independent training and benchmark submissions have a side-effect-free, budgeted review and durable, idempotent progress. |
| A37 | One base receives several specialists | Each approved adapter unlocks its own matched benchmark. A rejected sibling remains blocked. Trials require independent approval. Restart does not duplicate jobs. |

### 12.2 Proposed delivery sequence

1. **Catalogue and execution.** Establish asset identity, local and Hub acquisition, worker inventory, jobs, versioned configurations and one verified installation path.
2. **First complete comparison.** Import an existing adapter and compare it with its base on a custom workload. Deliver the matrix preview, matched controls, case drill-down and export.
3. **Adapter production.** Deliver direct SFT and optional transfer-kit preparation, then Cross-LoRA projection and Trans-LoRA distillation. Reuse the job queue, preparation, recovery, checkpoint selection and lineage across methods.
4. **Broader evaluation.** Add standard benchmark connectors, agent harnesses, switching and parallel protocols, multiple workers, richer comparisons and re-scoring.
5. **Automation and distribution.** Complete scheduled discovery, optional agent assistance, MCP coverage and reviewed Hub publication. Expose shared operations through MCP as each preceding area becomes available.

### 12.3 Choices left open

The first trainer decision is recorded in §13.7. Additional trainers, engines, harnesses, benchmark packages, transfer implementations, verified source–target pairs and subscription connectors remain open. The supported OS versions and additional isolation mechanisms for remote workers remain open. Section 13.9.6 resolves packaging for the server and headless client. Section 13 defines the application stack and local deployment.

## 13. Implementation architecture

Ship LoRAFactory as **one Python application** with a browser interface, one local SQLite database and a filesystem for large artifacts. A single machine can run the complete workflow. The same application can coordinate additional workers through its API.

### 13.1 Agreed stack

| Responsibility | Technology | Role in LoRAFactory |
|---|---|---|
| Application and HTTP server | Python, FastAPI, Uvicorn | Serve the web application, JSON API, job events and packaged browser assets |
| Application UI | Vue 3 and PrimeVue | Manage form state and provide standard controls for the catalogue, factory and experiment designer |
| Benchmark dashboard | Perspective | Provide the interactive grid, pivots, filters and charts through one dashboard library |
| Persistence | SQLite | Store catalogue metadata, configurations, job state, measurements, saved views and publication history |
| Scheduling | APScheduler | Trigger watches and schedule recurring work |
| MCP | FastMCP | Expose the same application operations and permission checks used by the web UI |
| Adapter training | Unsloth with MLX or CUDA | Train Direct SFT and Trans-LoRA target adapters through a pinned local installation. See §13.7. |
| Runtime management | uv and Python subprocesses | Manage isolated Python dependencies and supervise external trainers, engines, harnesses and runners |

### 13.2 Reuse standard UI components

Use the prebuilt browser distributions of Vue 3 and PrimeVue. Serve a static HTML entry point and ordinary JavaScript modules through FastAPI. Vue manages selections and local interactions. FastAPI validates submitted settings, resolves compatibility and returns the authoritative plan.

| Screen | Standard components | LoRAFactory supplies |
|---|---|---|
| Discovery and catalogue | PrimeVue DataTable, TreeSelect and Dialog | Asset metadata, revision history, filtering and acquisition actions |
| Installation and training | Stepper, Select, InputNumber, ToggleSwitch and Accordion | Supported options, effective settings, validation and resource estimates |
| Adapter transfer | Select, MultiSelect, Stepper, DataTable and Message | Source and target selection, module mapping, kit readiness, budget, stage progress and eligibility |
| Experiment designer | MultiSelect, DataTable and Message | Per-base adapter choices, matrix expansion, controls and exclusion reasons |
| Job monitor | ProgressBar, Timeline, Tabs and Toast | Durable job state, log events, retry and cancellation actions |
| Benchmark results | Perspective viewer with datagrid and charts plugins | Comparable measurements, baseline selection, saved views and links to individual cases |

For example, changing the selected base models updates the available adapters and engines. The operator can inspect the resulting combinations in a standard table, filter excluded rows and review the reason for each exclusion before launch. The server repeats validation when the operator freezes the plan.

### 13.3 Dashboard and data flow

1. **Select.** The operator chooses an experiment, workload, comparison and metric. FastAPI queries SQLite for the relevant records and applies the eligibility and matching rules in section 7.
2. **Prepare.** Python computes paired deltas and coverage before sending results to the browser. Each row identifies its scope, unit and originating records. One-to-many relationships such as training datasets must never duplicate a measurement.
3. **Explore.** Load the selected results as JSON into the Perspective web component. Users can pivot by model, adapter, engine or hardware, filter dimensions and switch between tables and charts. Keep full traces and generated answers on the server until requested.
4. **Save and revisit.** Store the Perspective layout alongside the server-side filters, baseline and metric revisions. Reopening a view restores both the data selection and its presentation. Preserve the distinction between a live view and a frozen export.

Perspective is the sole dashboard library. Its browser-side aggregations must respect the metric definitions in section 7. For example, a change in grouping that requires a new p95 triggers a server calculation from the underlying timings. Averaging displayed p95 values would give a misleading result.

### 13.4 Scheduling, execution and storage

- **One application process by default.** Start Uvicorn with a single application process and one scheduler. APScheduler triggers discovery and recurring work. The application records each job in SQLite before dispatch and uses its request identity to prevent duplicate submissions.
- **Durable execution.** A dispatcher checks dependencies and resource reservations, then starts the selected tool in a supervised subprocess or assigns it to a registered worker. Capture progress, logs, outputs and exit status against the attempt. On restart, reconcile outstanding attempts before releasing reservations or retrying work.
- **Local storage.** Keep SQLite on the application host. Use WAL mode, short write transactions and batched telemetry updates. Remote workers exchange commands and events through FastAPI. Model files, datasets, adapter weights, checkpoints and large traces stay in the Hub cache or managed artifact storage.
- **Shared operations.** The browser and FastMCP call the same Python services for preview, submission, cancellation, comparison and publication. Both receive the same job identity and validation results. A browser or MCP disconnect leaves running work intact.
- **Runtime isolation.** Use uv to pin Python dependencies separately for each compatible tool installation. Run native executables directly where appropriate. Apply the cleanroom controls in section 3 independently of Python dependency management.

**Transfer execution.** Both methods use the existing Python application, job queue and worker interface. Run projection in an isolated numerical environment with declared supported weight formats. Compose Trans-LoRA from generation, filtering, teacher inference and SFT jobs. Schedule them sequentially when necessary to release model memory between stages. Keep reusable weight decompositions, discriminator artifacts and derived datasets in managed storage. Store their lineage and availability in the catalogue. No additional always-on service is required.

### 13.5 Packaging and deployment

Include pinned, precompiled browser assets in the Python distribution. Package Vue, PrimeVue, its theme and icons, and the matching Perspective client, viewer, grid and chart modules with their required styles, workers and WebAssembly files. Preserve asset paths and load the dashboard modules when the results screen opens.

Developing and deploying the application requires **no Node.js, npm, frontend compilation or external CDN**. The local UI and saved benchmark results remain available offline. Hub operations and configured remote services require their respective connections. The initial deployment needs no separate database server, message broker, analytics server or container runtime.

### 13.6 Implementation acceptance criteria

| ID | Acceptance condition |
|---|---|
| I01 | With Node.js absent and external network access disabled, the installed application opens its catalogue and displays a previously saved benchmark comparison, including the grid and charts. |
| I02 | The experiment editor shows the same eligible combinations and exclusion reasons as an MCP preview of the same selections. |
| I03 | Reopening a saved comparison restores its baseline, filters, grouping, metric definitions and visualisation. |
| I04 | Changing a dashboard grouping preserves matched observations and produces the same aggregate as the corresponding server-side comparison. |
| I05 | Restarting the application reconciles active work and scheduled scans without submitting duplicate jobs. |

### 13.7 Unsloth trainer implementation · 23 December 2026

**Decision.** LoRAFactory 0.2.1 uses Unsloth as the default trainer for Direct SFT and for fitting the fresh target adapter in Trans-LoRA. Apple Silicon is the first verified platform. The existing CPU implementation remains available as the explicitly selected `cpu_reference` trainer for small regression cases. No job can choose the CPU trainer as a fallback. Cross-LoRA continues to project weights and has no trainer or training checkpoint. The trained task discriminator, generation, filtering and teacher labelling remain separate stages under §§4.4–4.7.

**Rationale.** Unsloth supplies the optimisation loop and device-specific model code. Using its Python APIs inside a supervised process gives the application control over the precise loss mask, training and validation rows, callbacks and selected checkpoint. It also lets one queue serve both accelerator paths without an additional Studio server. Keeping the installation separate allows Unsloth to run with Transformers 5 while the independent loader and existing inference connectors use the application's locked Transformers 4 environment.

#### 13.7.1 Installations and supported configurations

| Recipe | Local worker and trainer | Precision and training-time quantisation | Evidence |
|---|---|---|---|
| `unsloth-mlx` | macOS 15 or later on arm64. [FastMLXModel](https://github.com/unslothai/unsloth-zoo/blob/main/unsloth_zoo/mlx/loader.py) and [MLXTrainer](https://github.com/unslothai/unsloth-zoo/blob/main/unsloth_zoo/mlx/trainer.py) from Unsloth Zoo, MLX and Metal | FP16 by default. BF16 is configurable. Optional 4-bit affine quantisation on load. | Apple M1 Max, macOS 27.3, Python 3.12.13. Verified FP16 and 4-bit on a tiny generated Llama. |
| `unsloth-cuda` | Linux or Windows x86-64, first visible NVIDIA CUDA device. [Unsloth FastLanguageModel](https://github.com/unslothai/unsloth) and [TRL SFTTrainer](https://huggingface.co/docs/trl/en/sft_trainer) with PEFT | FP16 by default, BF16 subject to the device probe, optional bitsandbytes 4-bit loading. | [Linux CUDA hardware verification](evidence/unsloth-cuda-linux.md) on an RTX PRO 2000 Blackwell. Windows package resolution only. |

Both recipes pin `unsloth==2026.12.14`, `unsloth-zoo==2026.12.11`, `transformers==5.18.0`, `trl==1.20.0`, `peft==0.22.0`, `datasets==4.8.5` and `torch==2.14.1`. MLX adds `mlx==0.33.0`, `mlx-lm==0.32.2` and `mlx-vlm==0.8.5`. CUDA adds `bitsandbytes==0.51.0`. The Windows recipe selects `torch==2.14.1+cu130` and `torchvision==0.29.1+cu130` from the official PyTorch wheel directories and pins `triton-windows==3.9.0.post30` to provide GPU builds. The release of Unsloth Zoo used here constrains MLX-VLM to 0.8.5 or earlier. The MLX connector handles text only. All secondary package versions are recorded at installation. The application requires its `ml` extra for tokenisation and verification.

The UI, preset compiler and shared trainer check use the same registry of devices and recovery modes. Auto selection requires exactly one recipe compatible with the OS, architecture and OS version. If none or several match, report the problem before installing anything. An explicit selection must match its verified installation. This keeps a hardware assignment reproducible and lets the service run on machines without a local accelerator. Host eligibility alone never verifies a GPU.

1. **Review.** Runtimes and MCP use `runtime_recipes` and `runtime_preview` with the recipe ID. Expose the host gate, pinned packages, source, commands, access, prerequisites, wrapper hashes and expected outputs. An administrator submits `runtime_install` with the reviewed ID and SHA-256 digest. An installation gets its own ID and `installations/<id>/env` under the data directory. Rebuilding preserves existing installations.
2. **Install.** Use uv with the application interpreter. Dependency installation can contact the Python package registry and any PyTorch wheel directories in the reviewed recipe. Resolve the interpreter and package directories using the native virtual environment layout. Separate HOME, Hugging Face and XDG caches and disable online Hub access, reporting and tokeniser parallelism during model operations. This is native host execution with dependency isolation. The process retains host filesystem access. Use trusted packages and weights.
3. **Verify.** Check all pins, imports and device availability, including a Metal matrix operation on Apple Silicon. In private temporary storage, generate a two-layer random Llama and local tokenizer, train one step and independently verify the saved adapter. Persist the log, device evidence, changed-logit measurement, versions and status. Remove the probe data. A failed probe keeps its record and prevents selection. This probe establishes a minimal working trainer. Larger models and additional precision modes need their own evidence.
4. **Bind.** Record the installed interpreter, recipe digest, hardware description, distribution inventory and environment fingerprint. The fingerprint uses the interpreter and environment configuration, package names and versions, installed-file sizes and modification times, and metadata and RECORD contents. It detects ordinary drift. It does not cryptographically attest every library file. Preview reads these files without importing the trainer or running its interpreter. Recompute at submission and execution. Reject stale, changed, retired, missing or mismatched installations. An administrator can request `runtime_probe` or `runtime_retire`. Changes to pinned dependencies require a fresh installation. After a launcher update, re-probe and preview again. Preserve the operator’s CUDA_VISIBLE_DEVICES setting in every isolated process, including an empty mask. Record its digest in the CUDA probe and require another probe if visibility changes. This prevents a queued job from overriding the assigned device.

#### 13.7.2 Plans, inputs and settings

The web Factory and MCP share `factory_preview` and `factory_launch`. The transfer endpoints `trans_preview` and `trans_launch` bind the same target trainer. A preset names `trainer`, `device` and the explicit verified `installation_id`. A missing installation prevents execution. The plan stores the supplied preset, resolved preset, trainer descriptor, backend options and target estimates. The operator submits the reviewed plan digest as `expected_digest`. Direct SFT retains the existing seed and preset variation grid. A changed model revision, mix, training setting, runtime or backend configuration requires a new review.

| Setting | Default and supported behaviour |
|---|---|
| Trainer and device | `unsloth` with `mlx` on Mac or `cuda` on a compatible Linux or Windows host. The chosen installation must match the device. |
| LoRA | Rank 4, alpha 8, dropout 0, no bias training, targets `q_proj` and `v_proj`. Also accept `k_proj`, `o_proj`, `gate_proj`, `up_proj` and `down_proj` where present. |
| Model | Locally pinned Hugging Face floating-point safetensors, sharded or single-file, standard configuration and tokenizer. No remote model code. Reject missing projections, impossible ranks and context overflow. |
| Loading | `dtype` is `float16` or `bfloat16`. `quantization` is `none` or `4bit`. The latter quantises the frozen base at load. A matching original floating build remains necessary for independent verification. |
| Examples | Maximum length 512 tokens, right truncation, final completion loss, no packing. Draw the frozen weighted mix with replacement using its recorded seed. Keep validation rows separate. |
| Optimisation | AdamW, constant learning rate 0.0002, zero warm-up, weight decay 0.01, gradient norm ceiling 1, micro-batch 1, accumulation 1, seed 42 and 10 update steps. Effective batch equals micro-batch times accumulation for the single device. |
| Reporting and selection | Log every update. Default save interval equals the update count unless supplied. Validate at save boundaries when a validation slice exists. Select `final` or the lowest validation loss via `best_validation`. CUDA best selection requires the save interval to divide the step count. Trans-LoRA uses `final` because the derived dataset has no validation split. |

The current header checks admit the text model types `llama`, `mistral`, `qwen2`, `qwen3`, `gemma`, `gemma2` and `gemma3_text`. Admission is a compatibility check only. Prequantised sources, custom model code, unsupported target names and unrecognised preset settings are excluded. Header inspection sums rank times the input and output dimensions of each matched matrix. Unmeasured hardware limits remain unknown. The connectors support a subset of the broader controls in §4.2.

Tokenisation uses the same application code as the token inspector. Encode the prepared prompt and completion separately without automatic special tokens. Append one EOS to the completion, assign label −100 to the prompt, and truncate both arrays together. Reject a row without a supervised token after the causal shift. The trainer receives the actual token IDs and labels. MLX uses sequential order with extra EOS insertion and length sorting disabled, and gradient checkpointing enabled. CUDA uses the TRL sampler and dynamic padding with masked padding labels, skips dataset reprocessing and disables gradient checkpointing. The two implementations may differ in order, precision and quantisation. Comparing their scores requires a matched evaluation.

#### 13.7.3 Execution and artifact contract

1. **Dispatch.** A leased local `factory_train` or `trans_run` attempt invokes the shared supervisor. The service owns one scheduler and the persistent SQLite queue. Accelerator training occupies the exclusive local compute slot. Remote ML dispatch remains outside this implementation. The owner uses a nonblocking file lock on POSIX and a byte-range lock on Windows. The dedicated interpreter runs `python -I -u unsloth_runner.py <attempt>/unsloth.json`. The command uses a fixed packaged entry point and passes no shell fragments or credentials. Cancellation checks the job identity before stopping its POSIX process group or Windows process tree.
2. **Train.** The MLX path uses `FastMLXModel.from_pretrained` with an absolute path, explicit dtype and quantisation, text-only loading and remote code disabled. It checks the projection modules and loaded bit widths before `get_peft_model`. `MLXTrainingConfig` and `MLXTrainer.train` own the updates. The CUDA path uses exact local model selection, logical device 0 within the assigned visibility mask, `FastLanguageModel.get_peft_model`, `SFTConfig` and `SFTTrainer.train`. It checks the effective LoRA configuration and loaded quantisation. No external training service, GPU emulation or model download is required during a run.
3. **Report.** Preserve `train.json` with the original rows and run identity, the private tokenised input `unsloth.json`, `trainer.log`, native saves, `result.json` and `verification.log`. Direct attempts use `training/<job>/attempt-<n>/`. Target fitting uses `transfers/<job>/attempt-<n>/`. The transfer retains its upstream stages separately. Forward structured step, validation and checkpoint events into Jobs. Include learning rate and loss, plus throughput, peak memory, elapsed time, token count and gradient norm when reported. Missing metrics remain unavailable.
4. **Select and export.** Keep native saves in `native/checkpoint-<step>/`. On a completed save event, copy adapter weights and configuration to a private staging directory, add the resume manifest, hash the contents and rename atomically to `checkpoints/<step>-<digest>/`. Select only a completed step. MLX explicitly reloads every trainable tensor from the selected snapshot, then uses Unsloth's PEFT export. CUDA saves the selected PEFT model. The catalogue receives the separate `adapter/` directory with `adapter_config.json` and `adapter_model.safetensors`. Optimiser state, logs and examples stay outside that directory.
5. **Verify independently.** Recheck the base digest. Run `python -m lorafactory.verify_peft <attempt>/train.json` in the application ML environment. Require the reviewed rank, alpha, dropout, supported scaling, exact layer coverage, paired finite matrices and correspondence to the selected checkpoint. MLX stores its A and B factors transposed relative to PEFT. Check each transpose for equality and check the MLX scale against alpha divided by rank. For CUDA, compare the native and exported PEFT tensors directly. Load the original base once on CPU at its stored dtype, compare the reloaded weights, and compare logits with the adapter disabled and enabled for up to three examples of at most 64 tokens each. Require finite values and a nonzero difference. This detects a missing or ineffective adapter. It cannot establish task improvement or equality of inference across quantisation schemes. Allow host memory for the floating-point base.
6. **Register.** Only after these checks succeed, import the exported build and record the production method, base ID and digest, specialist, plan, training job, selected step, trainer identity, installation fingerprint, device, precision, quantisation, encoding and any recovery parent. Preserve the mix for Direct SFT or the kit, source teacher, generated inputs, labels and derived dataset for Trans-LoRA. The normal inference-engine activation probe still applies before benchmarking.

#### 13.7.4 Interruption and recovery

`checkpoints` and `recover_training` accept either training job type. A recovery request identifies the original job, step, checkpoint digest and mode. Recompute the digest and verify the frozen plan and base. Enqueue a separate job and retain its parent. Trans-LoRA recovery uses the retained generation and labelling stages when their cached inputs and outputs validate.

| Trainer | Recovery offered | Reason |
|---|---|---|
| Unsloth MLX | Warm start or restart | An MLX warm start restores the adapter tensors and starts a new optimiser and step schedule. The installed trainer's native saves do not establish complete RNG and sampler replay under §9. |
| Unsloth CUDA | Restart | Restore of optimiser, schedule, sampler and RNG state has no hardware verification. |
| CPU reference | Warm start, restart and eligible exact resume | Earlier compatible final-selection checkpoints have a separate tested state format. Never load these into Unsloth. |

A restart begins from the pinned base. Refuse unsupported modes and incomplete, stale or altered checkpoints. A pre-upgrade training plan with no explicit trainer must be reviewed again. Retain the old job and its artifacts for inspection.

#### 13.7.5 Implementation and verification references

- [Installation recipes and probes](lorafactory/runtimes.py), [preset compiler](lorafactory/presets.py), [Factory](lorafactory/factory.py), [Trans-LoRA](lorafactory/trans.py) and [recovery](lorafactory/recovery.py) implement the shared application services.
- [Supervisor](lorafactory/unsloth_jobs.py), [worker entry point](lorafactory/unsloth_runner.py), [MLX](lorafactory/unsloth_mlx.py), [CUDA](lorafactory/unsloth_cuda.py) and [independent verification](lorafactory/verify_peft.py) define the process and artifact contracts.
- [Agent instructions](TRAINER-CHECK.md) use [one hardware test](scripts/check_unsloth.py) for auto and explicit device selection. It validates the selected backend, checkpoints and independent reloads for both unquantised and 4-bit training. The [browser check](tests/browser_unsloth_check.py) reuses the successful job’s device and installation. [Continuous integration](.github/workflows/verify.yml) separately covers the application, CPU model tests and packaging on all three host systems.
- [Reproduction and measurements](evidence/unsloth.md) cover the isolated installation, real Mac training, checkpoint handling, adapter conversion, web submission and MCP parity. [Support matrix](SUPPORT.md) distinguishes physical tests from package resolution and test doubles.

### 13.8 Managed inference servers · 24 December 2026

**Scope.** In 0.3.0 the Engines screen and MCP expose the same native installation and server services. The training selections in §13.7 remain independent. The workspace owner supervises local servers across browser and MCP disconnects. Closing the owner stops its children while retaining the profiles. A restart requires an explicit start to avoid silently allocating the operator's accelerator memory.

**Release selection.** [Release discovery and installation](lorafactory/engine_installs.py) page through the official [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) and [vLLM releases](https://github.com/vllm-project/vllm/releases) and accept exact tags. A reviewed plan binds the tag, architecture, target, absolute destination, release URLs, file sizes and checksums. For older files without published digests a separate download calculates SHA-256 for another review. The queued install resolves the selection again and checks each file before extraction or installation. Unavailable targets and changed inputs block execution.

**Isolation.** Per-tag, per-target directories under `<data-dir>/engines/` keep native libraries and each vLLM uv environment independent of trainers, other versions and the application. The [Metal resolver](lorafactory/engine_metal.py) checks the [official plugin](https://github.com/vllm-project/vllm-metal) against its declared core release and reads pinned PyTorch requirements from the verified wheel. A fingerprint records the deployed build. Native programs have host privileges. Use trusted software and model files.

**Launch.** [Template validation](lorafactory/engine_commands.py) parses arguments before substituting the installed executable, exact model and optional adapter paths, host and port. The same vector is reviewed, saved and checked before launch. Supported tuning flags are editable. CPU and accelerator selections are validated. The defaults bind only to `127.0.0.1` on configurable ports `18081` and `18082`. [The owner](lorafactory/engines.py) leases the input replicas, starts a process group or Windows process tree and checks listener ownership, health and served identity. Instance-specific logs and caches stay in the engines directory.

**Evaluation.** [The direct connector](lorafactory/engine_protocol.py) uses [llama.cpp per-request LoRA selection](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) or the [vLLM base and LoRA aliases](https://docs.vllm.ai/en/stable/features/lora/). This avoids switching shared adapter state between control and adapted requests. [Benchmark plans](lorafactory/benchmark.py) record the running instance, installation fingerprint, command, device, asset digests and endpoint. A restart invalidates the previous activation probe and plan. Unconfirmed controls and incorrect adapter acknowledgements are rejected.

See the [operator guide](ENGINES.md), [service contracts](CONTRACT.md) and [verification evidence](evidence/engines.md).

### 13.9 Distributed execution and contributors · 24 December 2026

This section defines the distributed execution milestone for 0.4.0, delivered together with §13.10 in the 0.5.0 packages. It resolves the remote packaging choice in §12.3 and extends §§3, 6, 7, 9–11 and 13.4–13.8. The [acceptance checklist](ACCEPTANCE.md) records what has been demonstrated.

#### 13.9.1 One centre, many executors

Run one authoritative LoRAFactory server with the UI, MCP, catalogue, configurations, specialists, presets, workload history, scheduling policy, user registry, approvals, frozen plans, job and attempt history, logs, results and contribution ledger. A server without an accelerator or ML libraries must be able to drive the entire remote workflow. Local execution is an explicit option. Adding workers must never require sharing SQLite over a network, mirroring the entire catalogue or running a second scheduler.

A worker is a separately installed, outbound-polling client in its own persistent data directory. Its bounded responsibilities are hardware discovery, verified input staging, maintaining the exact requested runtimes and engine processes, executing typed operations and returning evidence. It may persist replicas, installation details, process state, run journals and recovery material. Only the centre decides what work is authorised, which configuration is current and which results count. No worker receives owner browser sessions, MCP credentials, provider credentials or another worker's assignments. Enrol only trusted hosts. A worker can read its assigned material and report measurements, and the centre cannot attest to its honesty.

The owner UI and its scoped MCP endpoint stay on loopback. A separate authenticated portal serves account users and their MCP clients under §13.10. Remote deployment uses a separate worker-only listener over TLS or a protected tunnel to loopback. One owner process holds the scheduler lock. Workers need no incoming ports. Model serving stays on the selected worker's loopback interface with the configurable ports, exact upstream version, isolated installations and command variables in §13.8. This lets the benchmark run next to the model without publishing inference endpoints.

#### 13.9.2 Users, device sign-in and attribution

Provide a **Users** screen and equivalent service commands. A contributor has a stable ID, editable display name, optional locally stored profile picture, enabled status, linked workers and separate training and benchmarking totals. Validate file format and size. Renaming, replacing a picture, disabling a user or revoking a worker must preserve historical contributions. The owner may explicitly assign a local contributor. A profile alone grants no access. See §13.10 for account credentials and roles.

A headless worker asks for a short-lived device grant. It displays the address of the approval screen and a short human-readable code, keeps the high-entropy device code private and polls at the instructed interval. In Users the operator enters the code, reviews the requested identity and machine name, selects an enabled contributor and approves or denies the request. Expiration, denial, excessive polling, reused codes and identity conflicts must produce clear responses. Exchange a grant once for a worker-specific bearer credential. Bind the local credential to the server and identity, store a verifier centrally, and support immediate revocation and subsequent explicit re-enrolment. Pre-provisioned tokens remain available for managed installations and cannot override a device-managed identity. This is a LoRAFactory grant inspired by [Codex device sign-in](https://developers.openai.com/codex/auth/) and [RFC 8628](https://www.rfc-editor.org/rfc/rfc8628.html). It requires no external OpenAI account.

Pin the contributor when the centre queues work. Count one successful trained adapter per Direct SFT or Trans-LoRA training job and one completed measured trial per benchmark cell and repetition, including controls. Count a successful recovery once. Exclude previews, projections, preparation, installations, probes, warm-ups, scoring passes, failed or cancelled units and duplicate deliveries. Deduplicate using durable job or worker/trial identities in the same transaction that accepts completion. Leave unassigned work unattributed. This measures work supplied by a contributor's machines independently of who submitted it.

#### 13.9.3 Inventory, dispatch and transfer

The **Workers** screen shows identity, contributor, last check-in, online status, active work, OS and architecture, CPU model and cores, physical and available memory, available storage, accelerator backend, device identifiers and memory, driver and software versions, installed runtimes and reservations. Report unknown values explicitly. Apple Silicon unified memory is one budget. Record stable machine and software facts by snapshot ID. Keep fluctuating availability, reservations and heartbeat times separate so a change in free RAM does not invalidate every plan.

Support explicit selection and resource-based matching. Check heartbeat freshness, platform, CPU, RAM, disk, GPU count, requested device type, device IDs, memory and reservations. Provide reasons for rejection. Resolve matching to a named worker before review and bind the reviewed snapshot. Recheck on claim. Never substitute a worker, device, runtime, engine version, model or adapter. A detected accelerator still needs the actual runtime and workload probes.

Expose the same operations through the web application and MCP. A central transfer preview lists the exact operation, parameters, target worker, requirements, immutable asset manifests, versioned input record identities and digests. Reviewing it sends no bytes to a worker. Explicit execution must match that review. A remote planning operation can then stage the reviewed data and calculate a worker-specific preview. Launch requires the normal second confirmation of the actual plan or installation digest. Revalidate hashes, immutable inputs and snapshot before execution. Transfer only the required models, adapters, datasets, prepared splits, mixes, transfer kits and benchmark cases. Never interpret a server-local path as a worker path.

Bind each download, upload, renewal and completion to the authenticated worker, assigned job, attempt and unexpired lease. Stream content, resume interrupted transfers where possible and check lengths, file lists and SHA-256 before registration. Preserve catalogue IDs and lineage. Accept only managed relative paths, reject traversal and links, and store returned content under server-controlled paths. The centre receives verified adapters, conversion outputs, checkpoints, transfer evidence, benchmark trials and scoring records. A worker's local cache is expendable for completed results. A live engine, a pending frozen plan or recovery that requires a particular runtime stays pinned to that worker.

#### 13.9.4 Operations and failure handling

Workers must support installing, probing and retiring trainer environments, all three adapter production methods, transfer-kit preparation, conversion, managed llama.cpp and vLLM deployment and supervision, benchmark probes, planning, freezing, trials and re-scoring. Keep the same validation, subprocess isolation, contamination checks, checkpoint rules and immutable experiment conditions as local work. Use an explicit operation allowlist. The protocol offers no general shell. Engine release and install choices reflect the worker's OS and architecture. The centre retains the selected configuration, returned profiles, logs, results, comparison views and trial provenance.

A worker pulls one assignment at a time, renews the lease throughout staging, computation and upload, and sends progress and redacted logs. Different workers may run concurrently. A cancelled, expired, revoked or superseded attempt cannot commit. Stop supervised work on lost authority. Preserve attempt history, reconcile after interruption and require explicit recovery or retry where resuming would change execution. A worker outage must never trigger silent local execution. The owner must be able to inspect the job, assigned worker, input review, failure, outputs and available recovery modes centrally.

#### 13.9.5 Benchmark workload curation

Provide a dedicated **Workloads** screen independent of experiment scheduling and result analysis. Create, inspect, search, tag, duplicate, edit, order, import and export case collections. Support warm-up cases, measured cases, expected outputs, per-case limits and multiple-choice imports with provenance. Validate and review a draft before committing. Saving an edit produces a new immutable revision with a stable family identity and history. Archive or restore a family without changing any existing experiment. New experiment selectors offer the active current revisions. Frozen plans, historical comparisons, contamination checks and remote transfers retain the exact selected version and case order. See the [curation guide](WORKLOADS.md).

#### 13.9.6 Deliverables and acceptance

Ship two independently installable, versioned release artifacts from the same source revision. The server distribution adds the browser UI, scheduler and MCP. The worker distribution supplies a headless CLI and the execution code, with optional ML dependencies chosen for its host. Publish separate checksums and installation instructions. Test each in its own clean environment on Linux, macOS and Windows. Shared source keeps the operation and evidence formats consistent without requiring the browser stack on compute hosts. See [release packaging](RELEASES.md).

Acceptance requires a server with no ML dependencies and separate workers, approval and revocation, live hardware and resource checks, reviewed input transfer, successful remote training and a matched benchmark, central evidence and contributor totals, lease loss and stale-result rejection, restart behaviour, both release installations and browser verification of all three new screens. Record host, fixture, runtime and limitations. Treat loopback process tests, simulations, different physical machines and accelerator-specific execution as distinct evidence.

#### 13.9.7 Implementation choices and rationale

| Decision | Reason and behaviour |
|---|---|
| One FastAPI owner with an optional second listener | The owner binds to loopback on 8790 by default. A dedicated worker listener exposes only grant, polling and file routes, using the same SQLite database and scheduler. A non-loopback bind requires a certificate and key. This keeps the owner cookie and MCP endpoint off the compute network. |
| Outbound requests and renewable leases | The client polls while idle, normally every three seconds. Heartbeats renew an active 60-second lease about every two seconds. The worker stops supervised work on rejected renewal or prolonged disconnection. Idle telemetry older than 60 seconds is offline. No external broker or inbound worker port is needed. |
| Separate device and user codes | An eight-character operator code expires after ten minutes. Five-second initial polling, a slow-down response, per-origin request limits and a one-use exchange bound to the approved user let an operator provision a machine without a browser on it. A private local credential file supports unattended restarts. |
| Enrolment address | With a TLS account portal and an explicit DNS name, the worker displays the authenticated portal's `/#users` link. A configured `--verification-origin` takes precedence, for example when the public port differs from the listener. The default loopback link is for an administrator on the centre. This lets a remote operator approve the displayed code without exposing the owner console. |
| Hardware and data pinning | A stable machine hash excludes fluctuating capacity. The server compares the worker, enrolment, operation, requirements, catalogue and record digests on submission and claim. The worker validates the runtime-specific preview again at launch. Automatic selection resolves to one eligible machine before approval. |
| Attempt-scoped delivery | Range requests and resumable one-MiB upload chunks keep retries bounded. Each file and the canonical manifest carry SHA-256 digests. The centre chooses final paths and commits catalogue registrations, stage records, trials and contribution entries with job completion in a single SQLite transaction. |
| Durable identity and private pictures | Use a stable generated user ID and an optional embedded PNG, JPEG or WebP up to 256 KiB. This avoids third-party avatar requests. A job records the contributor before execution, and successful children within a mixed outcome are counted individually. |
| Versioned curation | The editor saves a new workload record after digest review. Archive state belongs to the series. Referencing immutable version IDs keeps comparisons reproducible across edits and different workers. |
| Two wheels from one source | The server exposes `lorafactory` and `lorafactory-mcp`. The client exposes `lorafactory-worker`. Keep the shared Python package in separate environments and install optional ML dependencies only where needed. |

The [operation reference](CONTRACT.md), [deployment guide](DISTRIBUTED.md), [workload guide](WORKLOADS.md), [packaging instructions](RELEASES.md) and [execution evidence](evidence/distributed.md) accompany this contract.

### 13.10 User access, review and bulk execution · 24 December 2026

This amendment extends §13.9. The contribution ledger measures completed work independently of release approval. These rules apply equally to browser, HTTP and MCP clients.

#### 13.10.1 Authority and ownership

Every request has a server-authenticated principal. Maintain two roles, administrator and regular user. An administrator assigns roles, manages accounts, issues and revokes user access, approves worker enrolment and owns release decisions. A profile picture, submitted user ID, worker name or client-supplied role grants no authority. Keep worker credentials, browser access and MCP credentials separate. Disabled users immediately lose access. Treat the private, loopback-only owner console as an administrator console. A regular user must have a separately authenticated entry point that cannot issue an owner session. Protect non-loopback connections with TLS.

The main server is the reserved execution target `local`. Only administrators may execute training or benchmarking there, including indirect launches, probes, conversions, retries, cloned plans, recoveries, batch submissions and nested actions. Administrators can also dispatch to registered workers. Regular users can read released inputs and workloads, review, submit, inspect and control their own training and benchmarking on enabled workers registered to them. They cannot dispatch to another owner's worker, use an unassigned legacy token, change worker ownership, install arbitrary software or use the main server as fallback. Filter inventory, job history, logs, previews, results, control routes and exports on the server. Recheck ownership at submission and claim. Audit who requested execution separately from who supplied the hardware.

#### 13.10.2 Private candidates and approval

A completed training, projection or transfer adapter and every measured benchmark trial become review candidates. Apply the rule to local and remote work, including administrator submissions and bulk runs. No automatic approval. A candidate records type, immutable output identity, producing job and attempt, submitter, execution worker and contributor, input lineage, timestamps, status and decision history. The submitter can inspect their own pending or rejected submissions privately. Administrators can inspect all candidates in an **Approvals** screen and approve or reject them individually or as a reviewed selection. Record reviewer, time and reason. Require a reason for rejection. Conflicting or repeated decisions cannot release an output twice.

Keep pending and rejected outputs out of the shared Library, experiment selection, dashboard, aggregates, comparisons, exports, publication, scoring and input resolution by ID. Check access in the common service, including job payloads, result records and MCP. Only approved candidates may enter ordinary discovery and downstream work. A pending result never affects a public score or pair count. Rejection preserves review evidence and blocks dependent work with an explicit explanation. Re-running creates a new candidate. Preserve previously released workspace content during migration.

#### 13.10.3 Bulk server jobs

Provide an administrator-only **Bulk jobs** screen and corresponding preview, submit and status commands. Allow multi-entry training and benchmarking, independently or as one dependent campaign. Support applying a set of specialists to a new base, selecting existing approved adapters for benchmarking, and selecting workloads, engine, repetitions and an explicit job budget. Show the resolved base, specialist or adapter, trainer configuration, workloads, trial counts, dependencies, exclusions and blockers before submission. Pin the selected versions and parameters. Preview must have no execution side effects. Reject a stale review, duplicate entries and a budget overrun. Submission creates a durable campaign with per-entry status, job links and failures.

For a combined campaign, queue independent training entries first. Hold each dependent benchmark until the exact corresponding adapter is approved. Then use the approved adapter and matching control on the selected base. Require the normal activation checks and frozen benchmark conditions. Never substitute another build or use matching names as identity. A rejected or failed dependency blocks its branch without preventing independent branches from progressing. Persist campaign progress across restarts and avoid duplicate dispatch on repeated ticks or submissions. Each measured output still goes through Approvals before it can affect published comparisons. The owner can inspect and stop remaining work centrally.

#### 13.10.4 Acceptance

Verify with two ordinary users and an administrator. Exercise owner, user and worker sessions, disallowed direct and indirect local launches, foreign assignments and revoked access, successful own-worker training and benchmarking, private versus released results, direct object lookup, rejection and concurrent decisions. Exercise bulk training alone, benchmarking alone and a new-base campaign through the approval boundary. Verify restart and idempotency. Record implementation decisions and evidence in the operating guide and acceptance checklist.

#### 13.10.5 Implementation choices and rationale · 0.5.0

| Decision | Behaviour and reason |
|---|---|
| Three interfaces in one process | Keep the trusted owner console on loopback. Opt in to separate account and worker listeners with independent TLS settings. Each listener exposes only its own authentication mechanisms. This preserves one scheduler and avoids giving a remote browser or compute host the local owner session. Anyone with direct access to the owner port is an administrator. |
| User role and revocable access | Existing contributor profiles default to User. An administrator issues a random per-account token shown once. Store its hash and revalidate the token, role and enabled status on every portal request. The browser uses an HTTP-only, same-site cookie. API and MCP clients can use the account bearer. Rotation invalidates previous access. The device grant issues a distinct worker credential. |
| Common command and queue checks | The service derives the actor from the authenticated transport. A regular user gets a finite list of commands and nested worker operations. Check assignment when selecting, enqueueing and claiming work. This keeps hidden controls, explicit IDs, retries and automated clients subject to the same rules. Only an administrator may schedule execution on the main node. |
| Private production and review | Stage new local adapter and trial IDs under the producing attempt before other readers can see them. Register pending candidates as part of job completion or acceptance of verified worker uploads. Filter ordinary catalogue and result reads, including scoring and exports. Retain existing workspace releases on upgrade. The separate evidence view lets the submitter check private work and an administrator decide on an exact selection in one transaction. A stale item invalidates the whole selection. |
| Read consistency and retry history | Read release status and the corresponding catalogue entries, benchmark trials and scores in one SQLite snapshot. Validate a decision against the recorded producing attempt. A successful part of a mixed worker batch stays reviewable when another part is retried. |
| Automatic Trans-LoRA preparation | When Direct SFT includes an authorised kit request, wait for the specific source adapter's approval before running the kit job. Keep the producing account and worker, the reviewed data and the pinned plan. Rejection cancels that follow-up. The worker receives the full benchmark holdout for a Trans-LoRA transfer's overlap check. Teacher preparation alone requires no holdout transfer. |
| Contribution accounting | Count accepted successful units once at completion. The submitter and the host contributor can differ. Review determines visibility and downstream eligibility independently, so a later rejection does not erase the computation performed. |
| Durable server campaigns | Expand entries and pin the inputs in a digest before submission. Limit the explicit budget to 10,000 jobs. One specialist, one workload and one repetition need four jobs for training, activation probe, control and adapted trial. The ordinary scheduler advances each branch using stable stage identities and request keys, reconciling a job after an interrupted state update. Save the campaign once per scheduler pass when its state changes. The stage identities allow restart without double submission even if a job was queued before the last save. |
| Campaign retries and authority | Record the submitted parameters and reviewed plan as separate digests. An identical retry recovers the existing campaign even after an input changes. A changed request needs a fresh review. Recheck the submitter before advancing stages and before a queued job starts on the main node. Disable further execution after loss of administrator access. Running jobs may finish and their candidates still require review. |
| Approval-dependent benchmarking | Wait for the exact trained adapter to be released before probing and freezing a matched experiment. A profile bound to a particular adapter can evaluate that existing binding. Use an engine that loads a new adapter at execution time for a combined campaign. Hold measured trials separately for review and keep failures local to each branch. |

The [operator guide](DISTRIBUTED.md) includes the launch commands, enrolment flow, access boundaries, example campaign and recovery rules. The [execution evidence](evidence/distributed.md) separates live device checks, CPU fixtures and simulations.

### Design references

- [FineTuneForge](https://github.com/Fashimshi/finetune-forge) — reference workflow for preprocessing, training, evaluation and publication.
- [gitmanual](https://gitmanual.com/how-it-works) — locating setup evidence in project files.
- [Hugging Face Hub search](https://huggingface.co/docs/huggingface_hub/en/guides/search), [downloads](https://huggingface.co/docs/huggingface_hub/en/guides/download) and [transfer settings](https://huggingface.co/docs/huggingface_hub/en/package_reference/environment_variables) — discovery, pinned revisions, caching and transfer options.
- [PEFT checkpoint format](https://huggingface.co/docs/peft/en/developer_guides/checkpoint) — adapter files and base-model metadata.
- [Hub API](https://huggingface.co/docs/huggingface_hub/en/package_reference/hf_api) — publishing and conditional commits.
- [MCP tools](https://modelcontextprotocol.io/specification/latest/server/tools) — structured tool inputs and outputs.

### Transfer method references

- [Xia et al., Cross-LoRA](https://arxiv.org/abs/2508.05232) — data-free, training-free transfer of weight updates through subspace alignment and projection.
- [Wang et al., Trans-LoRA](https://arxiv.org/abs/2405.17258) — discriminator preparation, seed-driven synthesis and teacher supervision for a new target adapter.

### Implementation references

- [Vue and Web Components](https://vuejs.org/guide/extras/web-components.html) and [PrimeVue browser installation](https://primevue.dev/cdn/) — browser integration and reusable controls.
- [Perspective browser modules](https://perspective-dev.github.io/guide/how_to/javascript/importing.html) and [viewer plugins](https://perspective-dev.github.io/guide/how_to/javascript/installation.html) — precompiled assets and dashboard renderers.
- [FastAPI static files](https://fastapi.tiangolo.com/tutorial/static-files/), [SQLite WAL](https://sqlite.org/wal.html) and [uv projects](https://docs.astral.sh/uv/guides/projects/) — local asset delivery, persistence and environment management.
