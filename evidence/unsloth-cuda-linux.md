# Linux CUDA hardware verification · 23 December 2026

The [0.2.1 hardware check](../TRAINER-CHECK.md) passed at `f94f248c4ee280186e5f0c7629f48a24aca79eaa`. A separate run of the 0.2.0 fixture at `c230fb9c79d3b2a0be60806bba81190bfac6d412` produced the same Direct SFT measurements. Both ran in clean checkouts and fresh workspaces. No tracked files, dependencies or driver versions were changed for the tests.

## Environment

- Debian 13 x86-64, Python 3.12.16, uv 0.13.13. One visible NVIDIA RTX PRO 2000 Blackwell (16,311 MiB, compute capability 12.0), driver 615.78.08. The trainer reported CUDA 13.0 and `unsloth-cuda` on the assigned device.
- Trainer: Unsloth 2026.12.14, unsloth-zoo 2026.12.11, PyTorch 2.14.1, Triton 3.8.0, bitsandbytes 0.51.0, Transformers 5.18.0, TRL 1.20.0, PEFT 0.22.0 and datasets 4.8.5.
- Independent CPU reload: PyTorch 2.16.0, Transformers 4.57.6 and PEFT 0.18.1. PEFT warned about unrecognized configuration keys from the newer exporter. Native tensor comparison and both reload checks passed for this fixture.

## Results

The one-step CUDA installation probe changed logits by up to 0.049560546875. Direct SFT used a random two-layer Llama, nine training and three validation examples, rank 4 and alpha 8 on query and value projections. Both modes saved steps 1, 2 and 3. All eight exported tensors matched the selected native checkpoint in each mode. The two delta columns are maximum absolute logit changes against the floating base, first from the load check and then from an independent reload over 128 logits. Values below are rounded to six decimals.

| Mode | Training losses | Validation losses | Best step | Load delta | Reload delta |
|---|---|---|---:|---:|---:|
| FP16 LoRA | 4.802671, 4.846665, 4.847077 | 4.753836, 4.748569, 4.743144 | 3 | 0.027745 | 0.030267 |
| 4-bit QLoRA | 4.820713, 4.858671, 4.862440 | 4.785391, 4.780199, 4.775211 | 3 | 0.027344 | 0.030110 |

The 0.2.1 run also verified:

- Restart from the base reproduced the FP16 losses and step selection. Exact resume was rejected as expected; this is not warm start.
- Trans-LoRA generated 24 examples, accepted and labelled two and fitted a second random target for two steps. The final checkpoint matched; load and independent reload deltas were 0.013794 and 0.002476. The fixture uses permissive filtering and allows truncated teacher outputs.
- Chromium 153 and authenticated MCP returned the same preview digest. After the browser closed, the queued CUDA job completed one step, matched its native checkpoint and changed logits by up to 0.009155.

## Reproduction on 0.2.1

Use a new workspace on an authorized GPU host with registry access for the initial installs. No external model or dataset is needed. The browser check uses the successful training workspace.

```sh
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 OMP_NUM_THREADS=1
uv run --locked --extra ml --python 3.12 python scripts/check_unsloth.py .local/trainer-check --device cuda --trans --restart
uv run --locked --extra ml python -m playwright install --only-shell chromium
uv run --locked --extra ml python tests/browser_unsloth_check.py .local/trainer-check --device cuda
```

This verifies execution and adapter export on one Linux GPU configuration. It does not measure model quality, production throughput, BF16 training, multi-GPU scheduling or Windows CUDA support.
