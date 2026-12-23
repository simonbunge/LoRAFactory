# Application verification · 0.2.1 · 23 December 2026

These results cover the application, CPU reference fixtures and distribution. See [Unsloth verification](unsloth.md) for accelerator training. All model tests used generated local fixtures. The local host was macOS 27.3 arm64 with Python 3.12.13 and uv 0.14.0.

## Application and CPU tests

Run each command from the project root. Use a separate environment from a running service because uv synchronises the selected extras.

```sh
uv run --locked python -m pytest -q
uv run --locked python scripts/check_transport.py
uv run --locked --extra ml python -m pytest --with-ml -q
uv run --locked --extra ml python scripts/check_recovery.py
```

A fresh lightweight install passed 126 tests. The full suite passed 138 tests, including real model, conversion, adapter and validation checks. The warnings concerned the Starlette test client and PEFT's handling of GPT-2 Conv1D orientation. The recovery regression compared losses and adapter weights after resuming. A second run interrupted a supervised CPU job and completed the remaining work from a checkpoint. This exact replay check is specific to the CPU reference trainer.

The [host workflow](../.github/workflows/verify.yml) runs the two test suites, live transport and browser checks, CPU interruption and recovery, and wheel packaging on Linux, macOS and Windows. The macOS job targets the minimum OS version of the Apple Silicon trainer. The [browser instructions](browser-assets.md) also describe a separate comparison check using a scored fixture.

## Real comparison

Run these only in a fresh disposable fixture folder. The second script explicitly removes the synthetic training file and prepared slice in that fixture to verify the retained kit.

```sh
uv run --locked --extra ml python scripts/check_three_methods.py .local/release-fixture
uv run --locked --extra ml python scripts/check_trans_reuse.py .local/release-fixture
```

[Three-method evidence](three-methods.json) contains the plan and measured report. Twelve successful trials produced nine matched candidate/control pairs. The three repetitions each have one target control and three candidates. [Reuse evidence](trans-reuse.json) records two target adapters after removing the original task inputs, one kit preparation, a paused budget shortfall and an unchanged cached stage on resume. Only the local absolute test root has been replaced in these evidence files.

The random-model test explicitly used a discriminator threshold of 0.00001 and allowed truncated teacher responses. Both teacher completions hit the limit. The test establishes execution, retention and matching. It provides no evidence of quality gains. [Support](../SUPPORT.md) specifies model shapes, weight changes, runtime limits and unverified paths.

## Distribution

```sh
uv build --wheel
```

The built wheel contained 997 application files, all byte-identical to their sources. In a separate environment, the installed wheel passed the authenticated HTTP and stdio check, offline browser asset and navigation checks, real MLX training and browser submission. The MCP worker probe completed after the bridge disconnected. The owner HTTP session saw the same job.

## Interpretation

[Acceptance](../ACCEPTANCE.md) records per-scenario results. [Service interface](../CONTRACT.md) gives navigation and command coverage. The tests use controlled responses for Hub listing, downloads, reviewer quota, judge scoring and publication conflicts. No external publication, live paid profile or subscription was used. Wider certification would require authorized accounts, actual hardware and separately scoped external service checks.
