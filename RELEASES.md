# Server and worker packages

LoRAFactory produces two Python wheels from the same source revision. Both have the same version number. The server contains the application, bundled browser assets and MCP bridge. The worker contains the worker command and shared Python code without the web assets or web-server dependencies.

| Package | Command | Purpose |
|---|---|---|
| `lorafactory` | `lorafactory`, `lorafactory-mcp` | Central service and operator interface |
| `lorafactory-worker` | `lorafactory-worker` | Connect a worker to the central service |

Use matching versions of the two packages. Install them into separate environments even when the server and a worker share one machine. Both distributions contain the `lorafactory` Python module, so installing them into one environment can cause one installation or uninstall to overwrite the other. A server can still perform work locally without a separate worker package.

## Build the packages

From the source checkout with uv and Python 3.12 available, run the build and isolated-install verification.

```sh
uv run --locked python scripts/build_releases.py --out-dir dist/releases
uv run --locked python scripts/check_releases.py dist/releases --offline
```

Add `--offline` to the build command when the uv cache already contains the required build backend. `build_releases.py` checks that the source versions match and that both wheel entry points and contents satisfy their package contracts. It writes the wheels into `dist/releases/server` and `dist/releases/worker` and records their SHA-256 checksums in `dist/releases/SHA256SUMS`. The worker wheel is built directly from the Python files in this checkout, so new shared worker modules are included automatically. It omits the server's static files.

The verification command creates separate temporary environments inside `.local`, installs the wheels independently and checks the commands from outside the checkout. It starts the installed server, connects the independently installed client, probes the host, installs the offline scorer and checks its returned score. It also checks that the lightweight worker environment has no FastAPI, MCP, Uvicorn or APScheduler installation. The `--offline` option uses the local uv cache. The ML extra is defined on each package and uses the same dependency ranges as the source project. Additional engine and trainer installations have their own prerequisites.

## Install

On the central machine, install the server wheel with uv. Replace the filename with the downloaded version.

```sh
uv tool install --python 3.12 ./lorafactory-0.5.0-py3-none-any.whl
lorafactory --data-dir ./lorafactory-data --port 8790
```

On each worker machine, install the worker wheel in its own tool environment.

```sh
uv tool install --python 3.12 ./lorafactory_worker-0.5.0-py3-none-any.whl
lorafactory-worker --help
```

For training, activation probes or local model evaluation, install the `ml` extra on the machine that executes the job. Use the corresponding command in a fresh tool environment, with the wheel path adjusted to where you saved it. Quote the requirement so the shell preserves the brackets.

```sh
uv tool install --python 3.12 "./lorafactory-0.5.0-py3-none-any.whl[ml]"
uv tool install --python 3.12 "./lorafactory_worker-0.5.0-py3-none-any.whl[ml]"
```

The first command is for a server that will execute ML work locally. The second is for a worker that will execute ML work. A lightweight centre that only coordinates workers can use the first install shown above. If the lightweight tool is already installed, add `--force` to replace it with the ML-enabled installation.

Follow [device authorisation and TLS setup](DISTRIBUTED.md) to enable the worker-only listener, register a machine and link it to a contributor. For local testing start the server with `--user-port 8791 --worker-port 8792` and connect with `lorafactory-worker workstation-a --url http://127.0.0.1:8792 --data-dir ./worker-a --enroll`. Native accelerator drivers and reviewed trainer or inference engine installations are provisioned separately. Installing an ML extra can require substantial disk space and package downloads.

To verify a real training assignment between the installed packages, use `uv run --locked python scripts/check_releases.py dist/releases --offline --with-worker-ml`. The extra packages must already be available in the uv cache for an offline run. The lightweight server imports a generated tiny model and three examples, then sends the reviewed plan to the worker through its dedicated listener. The worker runs the CPU reference trainer. The check requires the returned checkpoint and verifies that the adapter enters Approvals and stays out of the shared Library. Accelerator and Unsloth checks are separate.

The wheel metadata specifies compatible dependency ranges. The checkout's `uv.lock` pins the development and CI dependency graph. Use a deployment-specific lock or constraints file if an installation must reproduce a particular dependency set.

## Tagged artifacts

The [release artifact workflow](.github/workflows/release-artifacts.yml) runs for a `v*` tag. It rejects a tag that differs from the package version, builds and verifies both wheels, and uploads two separately named downloadable workflow artifacts with the checksum manifest. The workflow has read-only repository permissions and does not create a GitHub Release or publish packages. The [cross-platform workflow](.github/workflows/verify.yml) also builds and installs both wheels on Linux, macOS and Windows. These automated packaging checks do not by themselves verify physical accelerator execution.
