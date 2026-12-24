# Running inference servers

Use **Engines** to install and run llama.cpp or vLLM on the machine hosting LoRAFactory. Training stays in **Runtimes** and **Factory**. An engine installation can serve several saved profiles on different ports. Each running profile loads one base and optionally one adapter.

## Install a version

1. [Start LoRAFactory](README.md#start) and open [Engines](http://127.0.0.1:8790/#engines). Choose **llama.cpp** or **vLLM**. The GitHub release menu lists 100 entries per page, marks prereleases and offers **Load older releases**. You can also type an exact release tag.
2. Choose an installation target. **Review installation** shows the tag, target, destination, source, file sizes, checksums and setup steps. It explains missing host or release support. Check that the packages match your device and drivers.
3. For older assets that lack a published SHA-256, choose **Calculate checksums**. This downloads the official files once and records local hashes without running the files. Review those hashes before installing. They establish consistency with the first download and provide no independent upstream signature. Changing the GitHub asset identity invalidates this review.
4. Choose **Install reviewed version** and follow **Jobs**. The job checks the release again, downloads and verifies the files, installs the engine and runs its version command. A verified installation appears under **Installed versions**. Its details include the installation ID used by the API and the [real hardware check](evidence/engines.md).
5. An install failure leaves a log. Review the issue, remove a partial installation using **Uninstall**, then review and install again. Other releases stay available.

New installations require access to GitHub. vLLM uses an isolated uv environment and downloads additional Python packages. On Apple Silicon the Metal plugin may require exact PyTorch packages from the official PyTorch index. Dependency resolution and memory requirements vary by release. GitHub rate limits can temporarily prevent listing or reviewing releases. Existing installations and local server controls work without the release feed.

### Target availability

| Engine | macOS | Linux | Windows |
|---|---|---|---|
| llama.cpp | Apple Silicon Metal, arm64 or Intel CPU | x86-64 or arm64 CPU, Vulkan or CUDA 13, x86-64 CUDA 12 | x86-64 or arm64 CPU, Vulkan or CUDA 13, x86-64 CUDA 12 |
| vLLM | Apple Silicon on macOS 15 or later with a matching Metal plugin or CPU wheel | x86-64 or arm64 CUDA or CPU wheel | No native Windows package in this connector |

The table describes the installer’s target choices. Each release needs a compatible server binary or wheel. The Metal path requires Python 3.12 or 3.13 and checks the plugin's declared vLLM core version. Linux wheels also depend on the host's Python ABI and system libraries. The app never switches to a different release or accelerator to make an install or launch succeed. See [physical verification and remaining gaps](evidence/engines.md).

## Configure and launch

Use **Library** to import and verify the local files. A copied asset stays under the workspace's artifact storage. A linked asset remains at its source. Bind each imported adapter to its exact target model in Library.

| Engine | Base model | Optional adapter | Default address |
|---|---|---|---|
| llama.cpp | A single GGUF file or a directory containing one GGUF | One compatible GGUF LoRA | `127.0.0.1:18081` |
| vLLM | A Transformers directory with tokenizer, `config.json` and safetensors weights | PEFT directory with `adapter_config.json` and `adapter_model.safetensors` | `127.0.0.1:18082` |

In **Configure a server**, name the profile, choose a verified installation, model and optional adapter, then set an unused port from 1024 through 65535. The service binds only to IPv4 loopback. Keep these local endpoints on a trusted machine. Processes on that machine can call them directly.

Selecting an installation fills in the command. Selecting an adapter adds that engine's LoRA arguments. The standard adapter templates are shown below.

```text
${EXECUTABLE} --model ${MODEL} --host ${HOST} --port ${PORT} --alias lf-base --lora ${ADAPTER}
${EXECUTABLE} serve ${MODEL} --host ${HOST} --port ${PORT} --served-model-name lf-base --enable-lora --lora-modules lf-adapter=${ADAPTER}
```

For a base-only server, leave **Adapter** empty. The generated command omits all adapter arguments. LoRAFactory resolves the variables from the reviewed installation, catalogue and server fields after splitting arguments, preserving spaces in paths. No shell is involved. The executable, aliases, paths and network options are fixed by the selected inputs.

You can append supported tuning options. For llama.cpp, examples include `--ctx-size 4096 --threads 6` and `--gpu-layers 20`. The CPU target sets zero GPU layers. For vLLM, examples include `--max-model-len 4096 --max-lora-rank 64 --gpu-memory-utilization 0.5`. Check the rank of the adapter and available memory. vLLM can reserve substantial memory by default. The tiny [test fixture](evidence/engines.md) uses an explicit KV cache limit. The [option list](lorafactory/engine_commands.py) rejects unknown flags, duplicate settings and overrides. Older releases may support fewer options.

Choose **Preview server**, inspect the command and resolved variables, then **Save server** or **Save and start**. Starting verifies the installation, asset revisions, device, process, listening port, health and model identities. Large models can take time to verify and load. Use **Logs** for server output. An occupied port blocks launch and leaves the existing listener untouched.

## Compare results

1. In **Server instances**, wait for **Running**. For a base-only test, proceed directly to Experiments.
2. To evaluate an adapter, open it in **Library** and run the activation probe with the running server as the probe engine. Check the result in **Jobs**.
3. Choose the same base, optional adapter, running engine, **Direct** harness and workload in **Experiments**. Preview the combinations, freeze and launch. Inspect the paired results in **Results**.

The base and adapter requests use the same server. llama.cpp must confirm a per-request adapter scale of zero or one. vLLM must acknowledge the requested `lf-base` or `lf-adapter` alias. The connector rejects missing token counts or a different model. Restarting the server creates a new instance. Repeat the activation probe and freeze a fresh plan for the new instance. In-flight trials prevent an ordinary stop. Queued trials fail if their frozen instance disappears.

## Files and lifecycle

All engine-specific files live under the selected LoRAFactory data directory.

```text
engines/
  llama-cpp/<tag>/<target>/       native release and runtime libraries
  vllm/<tag>/<target>/env/        private uv environment
  instances/<profile-id>/         private home, caches and per-launch logs
```

Profiles and installation records live in the workspace database. Models and adapters remain in the Library. Dependency separation gives native programs normal host access, so use trusted releases and local assets. Keep logs and database backups private.

Close a browser tab freely. The LoRAFactory owner supervises each process and stops its servers on shutdown. Start profiles explicitly after reopening the workspace. To change configuration, stop the server and choose **Edit**. To remove a release, stop and remove all profiles that reference it, then review **Uninstall**. This removes only that managed release and target. Library assets, prior results and instance logs remain.

## MCP and HTTP

[The command index](CONTRACT.md#command-index) lists the typed inputs and permissions. Use the same fields as JSON under `POST /api/{action}` or within the MCP tool's `params` argument.

- Call `engine_releases` with `engine` set to `llama.cpp` or `vllm` and a one-based `page`. Select a tag and target ID. Call `engine_install_preview` with those three fields.
- If the plan requires checksums, pass its `digest` with the same fields to `engine_pin_release` and wait for the job. Preview again. Submit the reviewed fields and new digest to `engine_install`. Both jobs require admin scope.
- Use `engine_list` for installations, profiles and the template defaults. Pass `name`, `installation_id`, `model_id`, integer `port` and optional `adapter_id` or `template` to `engine_preview`. Include the existing profile `id` when editing. Pass the same fields plus the returned `digest` to `engine_save`.
- Use the saved profile's `id` and its `plan_digest` as `digest` for `engine_start` or `engine_restart`. Poll `engine_list` and read `engine_logs` by profile ID. For a probe or benchmark, select `server:<profile-id>`.
- Stop with `engine_stop` and remove the stopped profile with `engine_delete`. Use the installation ID for `engine_uninstall_preview`, then pass that ID and the reviewed digest to `engine_uninstall`.
