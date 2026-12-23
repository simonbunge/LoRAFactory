# Release verification · 0.1.0 · 23 December 2026

This is the historical CPU release. See [Unsloth release verification](unsloth.md) for 0.2.0.

The build was exercised on macOS arm64 using Python 3.12.13 and uv 0.14.0. All model checks used local, generated tiny fixtures. The project runs without Node.js, a separate database, a job broker or a frontend build pipeline. Python Playwright and a disposable Chromium installation were used only for verification. Torch initialization and loopback binding required approval outside the development sandbox.

## Core and numerical tests

```sh
export UV_CACHE_DIR="$PWD/.uv-cache"
uv sync --locked --offline --extra ml
.venv/bin/python -m pytest -q --tb=short
LF_TEST_ML=1 OMP_NUM_THREADS=1 HF_HUB_OFFLINE=1 .venv/bin/python -m pytest -q --tb=short
.venv/bin/python scripts/check_recovery.py
```

The fast suite passed 54 tests. The full suite passed 60 in 31.46 seconds with four warnings. Starlette warned about its HTTP test client dependency. PEFT adjusted the expected Conv1D fan-in orientation in three tests. The validation test selected the lowest measured checkpoint loss and checked that a failed follow-on discriminator preparation left the source adapter usable.

Recovery produced two independent adapters from one specialist, resumed at step two and matched all four losses and adapter weights byte for byte. A second run cancelled an actual supervised job after checkpoint five and completed all 100 steps using exact recovery. The concurrency test ran simultaneous acquisition processes with a simulated provider. The worker tests used two separately authenticated local clients, separate roots and real SQLite state.

## Real comparison

Run these only in a fresh disposable fixture folder. The second script explicitly removes the synthetic training file and prepared slice in that fixture to verify the retained kit.

```sh
.venv/bin/python scripts/check_three_methods.py .local/release-fixture
.venv/bin/python scripts/check_trans_reuse.py .local/release-fixture
```

[Three-method evidence](three-methods.json) contains the plan and measured report. Twelve successful trials produced nine matched candidate/control pairs. The three repetitions each have one target control and three candidates. [Reuse evidence](trans-reuse.json) records two target adapters after removing the original task inputs, one kit preparation, a paused budget shortfall and an unchanged cached stage on resume. Only the local absolute test root has been replaced in these evidence files.

The random-model test explicitly used a discriminator threshold of 0.00001 and allowed truncated teacher responses. Both teacher completions hit the limit. The test establishes execution, retention and matching. It provides no evidence of quality gains. [Support](../SUPPORT.md) specifies model shapes, weight changes, runtime limits and unverified paths.

## Distribution

```sh
export UV_CACHE_DIR="$PWD/.uv-cache"
uv build --wheel --offline
uv venv .local/clean
uv pip install --python .local/clean/bin/python dist/lorafactory-0.1.0-py3-none-any.whl playwright
# Following a rebuild, refresh the wheel in the same clean environment
uv pip install --python .local/clean/bin/python --offline --no-deps --reinstall dist/*.whl
.local/clean/bin/python -I scripts/check_transport.py
```

The wheel SHA-256 was `5c827f3c296eeb1aeaf40674301ebc5873e7cce8ea1540faff0dd4a66cee7e57`. The clean environment omitted ML extras. The installed CLI and stdio bridge ran from a temporary directory and a submitted MCP worker probe completed after the bridge disconnected. The owner HTTP session saw the same job. No external provider was involved.

[Browser commands](browser-assets.md) were also run with `.local/clean/bin/python -I` against the installed wheel. Vendor integrity, navigation, method selection, actual matched comparison, rendered weighted task success, MCP preview agreement and saved chart restoration passed. All external browser requests were blocked and no such request was observed. The chart check compared Perspective's displayed group values with server ratios. Unequal denominators and percentiles were tested separately in tests/test_analysis.py.

## Interpretation

[Acceptance](../ACCEPTANCE.md) records per-scenario results. [Service interface](../CONTRACT.md) gives navigation and command coverage. The tests use controlled responses for Hub listing, downloads, reviewer quota, judge scoring and publication conflicts. No external publication, live paid profile or subscription was used. Wider certification would require authorized accounts, actual hardware and separately scoped external service checks.
