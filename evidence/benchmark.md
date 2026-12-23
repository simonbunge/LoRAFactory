# Benchmark verification

On 23 December 2026, the checks below ran with Python 3.12 on a macOS ARM64 host. They used locally generated tiny GPT-2 fixtures and the portable CPU reference trainer. No model downloads or external services were used.

- The benchmark and catalogue unit tests passed 27 tests. Provider and engine failure checks used controlled test doubles.
- A real queued base-only inference and scoring trial completed with the `transformers-local` engine.
- A five-step PEFT adapter and its base produced six paired trials, 24 case executions, three matched pairs and a second scoring pass over retained outputs. With `torch-gpt2-local`, one repetition produced two trials, eight case executions and one matched pair.
- A real queued agent case used a subprocess-bound loopback model endpoint. The random model returned an invalid action, which was retained as a failure. A test double separately exercised the read-only tools and verified the reference was not sent to the model. A real successful model tool call remains unverified.
- The performance fixture retained a warm-up and measured two output tokens over a 2.43-second serial dispatch-to-completion window, including process startup. First-token latency was unavailable.
- The adapter isolation check used the three-method fixture and tested base/A/B/A/base switching and concurrent independent sessions. All five switching and two concurrency comparisons matched the isolated references for the recorded prompt. A controlled failure response separately tested invalidation.

These observations establish the CPU fixtures, engines, formats and protocols exercised. They do not establish accelerator support, general model compatibility, streaming latency, loaded-server concurrency or unrestricted agent execution. For a real accelerator training check, use [TRAINER-CHECK.md](../TRAINER-CHECK.md).

## Reproduce the CPU checks

Run from the project root with `uv` available. The first sync requires registry access or a populated cache. Choose a fresh workspace name when repeating the three-method fixture.

```sh
uv run --locked --extra ml pytest tests/test_benchmark.py tests/test_catalog.py -q
uv run --locked --extra ml python scripts/check_benchmark_integration.py
uv run --locked --extra ml python scripts/check_three_methods.py .local/benchmark-check
uv run --locked --extra ml python scripts/check_isolation.py .local/benchmark-check/evidence.json
```

The generated `.local/benchmark-check/evidence.json` identifies the target base and direct-SFT adapter in the fixture catalogue. Pass it to the paired, agent and performance checks.

```sh
uv run --locked --extra ml python scripts/check_benchmark_pair.py --fixture .local/benchmark-check/evidence.json
uv run --locked --extra ml python scripts/check_benchmark_pair.py --fixture .local/benchmark-check/evidence.json --engine torch-gpt2-local --repetitions 1
uv run --locked --extra ml python scripts/check_agent_harness.py --fixture .local/benchmark-check/evidence.json
uv run --locked --extra ml python scripts/check_performance.py --fixture .local/benchmark-check/evidence.json
```

The results of a new run describe its host and fixtures. They do not imply that observed durations or random-model output will match the earlier run.
