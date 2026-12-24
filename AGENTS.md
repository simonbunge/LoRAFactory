# LoRAFactory · coding agent instructions

**Build the working application described in [LoRAFactory.md](LoRAFactory.md), version 1.2, as amended by the [0.5.1 retirement decision](RETIREMENT.md).** Deliver the source, usable web UI, MCP interface, packaged assets, automated tests and operating instructions. Continue through the full build. A plan, a scaffold, a mock dashboard or a successful first milestone is an intermediate result.

## Cross-platform verification

For a hardware test assignment, follow [TRAINER-CHECK.md](TRAINER-CHECK.md) and report the requested checks without starting a development task. Keep shared commands runnable on Linux, macOS and Windows. Derive accelerator selection and recovery options from the runtime recipes. A requested device must never silently fall back to a different one. Maintain the [cross-platform checks](.github/workflows/verify.yml) and distinguish host tests from physical training evidence.

## Start here

1. Inspect the repository, its instructions, current changes and any existing implementation. Preserve unrelated changes. If the repository is empty, initialise the Python project here. Work directly in the target project.
2. Read the specification, especially §§1, 4, 6–7 and 9–13. Use [BUILD.md](BUILD.md) for the implementation order and [ACCEPTANCE.md](ACCEPTANCE.md) for progress. The specification defines behaviour. The build guide supplies engineering defaults where §12.3 leaves choices open.
3. Identify the first incomplete milestone from actual code and evidence. Begin implementing it in this turn. In a new project, make the first change a runnable local service with persistent state and a real catalogue screen.
4. At each milestone run the relevant checks, fix failures, update evidence and continue. If a connector or external prerequisite is blocked, finish independent work and report the exact remaining gap. Ask only for a material decision that cannot be resolved from the specification or repository.

## Fixed decisions

- One Python application using uv, FastAPI, Uvicorn, SQLite, APScheduler and FastMCP. Use one scheduler owner and a persistent application job queue. Run ML tools in isolated subprocesses. Support additional workers over the API.
- Vue 3 and PrimeVue for the application. Perspective is the sole benchmark dashboard. Package pinned browser distributions, styles, workers and WebAssembly locally. No Node.js, npm, frontend build pipeline, runtime CDN, Docker requirement, second database or external job broker.
- The operator controls the application through ordinary screens. Web and MCP use the same application services. Agent assistance is optional. All core work must remain manageable from the web UI.
- Direct SFT is the only active training method. Preserve historical Cross-LoRA and Trans-LoRA data and compatible adapters. Never re-enable production, preparation or recovery of retired jobs. The [retirement amendment](RETIREMENT.md) supersedes the former M4 requirements.
- A preview has no execution side effects. Frozen plans identify exact inputs. No hidden substitutions of model, adapter, worker, configuration, provider or production method.

## Working discipline

Use small, complete changes that cross the necessary backend, UI and test boundaries. Reuse proven libraries and the contracts in §3.3. Avoid speculative abstraction. For routine choices, select the simplest compatible option and document it. Keep the original specification intact.

Use small local fixtures and isolated temporary storage for development. Avoid touching personal model caches, private datasets or existing services during tests. Do not publish, spend credits, use live subscriptions, run large training jobs or download large weights solely to demonstrate the build. Use authorised resources only. Never execute untrusted generated code without the isolation required by §3.2.

Keep a distinction between a test double and a verified integration. Real actions must invoke real implementations. Unsupported combinations must show a precise reason. Never inject demonstration results into the operational dashboard or claim hardware support based on a mock.

When interrupted, leave the active milestone, exact next action and any failing test in the progress section of ACCEPTANCE.md. On completion provide the launch command, verified capabilities, remaining limitations and the paths to evidence. Clearly identify any unfulfilled requirements.
