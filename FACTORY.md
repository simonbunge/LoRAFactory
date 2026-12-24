# Factory and adapter production

The Factory uses catalogue asset IDs. Local source assets must have a verified, unchanged replica. Preparation preserves source row numbers and hashes, mapping, explicit rejected rows, and a reproducible split. JSON, JSONL, CSV, and Parquet are accepted. Parquet requires the optional ML dependencies. The prepared SFT representation supports prompt/completion pairs or role-based conversations ending in an assistant response. Its assistant loss mask applies to the final completion. It does not yet support training on all assistant turns, custom token templates or tool roles. Use `data_tokens` with `base_id`, `data_id`, `index` and `max_length` to inspect the actual mask and truncation.

`data_inspect` accepts `dataset_id` and an optional `mapping` with `prompt`, `completion`, `input` or `messages` field names. Its digest binds the inspection. `data_prepare` accepts the same inputs, `expected_digest`, optional `drop_invalid`, `deduplicate`, `validation_fraction`, `seed`, and `group_field`. Invalid rows require an explicit decision. `mix_create` accepts `items` with `data_id` and positive `weight`, plus `draws` and `seed`. Training and validation hashes must not overlap. `specialist_create` accepts `name`, `objective`, and `mix_id` or `source_adapter_id`.

## Where jobs run and when outputs become available

Choose the machine with **Run on** before previewing the job. A regular user selects an active worker registered to their account. Administrators can also choose the main node. Each new adapter goes to **Approvals** after verification. An administrator must release it before it can be used for activation probes, benchmarking or publication. Review benchmark trials separately. For training multiple specialists on one base, see [Bulk jobs and dependent benchmarks](DISTRIBUTED.md#bulk-server-campaigns).

## Unsloth training

`factory_preview` defaults to `direct_sft` with `trainer=unsloth`. The application requires the `ml` extra for local tokenisation and independent PEFT verification. To install a trainer, read `runtime_recipes`, then call `runtime_preview` with `id=unsloth-mlx` or `id=unsloth-cuda`. Submit that ID and the returned `digest` to `runtime_install` with administrator scope. Once the job succeeds, use the **installation ID** from its result as `preset.installation_id`. The recipe ID and the job ID identify different records.

The same parameters work in the Factory web form, HTTP and MCP. Factory suggests the sole host-compatible device. Choose an installation that has passed its physical probe. For this Direct SFT example with a validation split, replace the three IDs with local records and use the installation's `recipe.device` for the device field.

```json
{
  "method": "direct_sft",
  "specialist_id": "<specialist-id>",
  "target_ids": ["<floating-model-id>"],
  "preset": {
    "trainer": "unsloth",
    "device": "<verified-device>",
    "installation_id": "<verified-installation-id>",
    "quantization": "4bit",
    "dtype": "float16",
    "target_modules": ["q_proj", "v_proj"],
    "rank": 4,
    "alpha": 8,
    "steps": 10,
    "save_steps": 5,
    "selection": "best_validation",
    "learning_rate": 0.0002,
    "max_length": 512
  }
}
```

For regular LoRA set `quantization` to `none`. For a mix without validation select `final`. Inspect `plan.rows`, `plan.trainer_runtime`, `plan.preset` and `plan.native_options`. Pass the same request plus `expected_digest=plan.digest` to `factory_launch`. Missing or changed installations, models and incompatible options block dispatch. Do not reuse a preview from an earlier installation.

Each attempt retains raw example and tokenised input files, its native saves and logs in private storage. The selected adapter must match the native checkpoint and load against the pinned base before registration. The PEFT verification process needs host memory for that floating-point model even for 4-bit training. The verification establishes that the adapter changes model outputs. Use a held-out benchmark to assess task quality. In Jobs, inspect `checkpoints` by job ID, then call `recover_training` with `id`, `step`, `digest` and one of the returned `modes`. MLX supports `warm_start` and `restart`. CUDA supports `restart`. Recovered runs have new job IDs.

The portable CPU regression fixture explicitly selects `preset.trainer=cpu_reference`. It is never selected as a substitute for a blocked Unsloth plan. For the tiny GPT-2 fixture use `device=cpu`, `target_modules=["c_attn"]` and a maximum length of 64. The CPU-only weight quantisation option is `cpu_int8_weight_only`. For the real accelerator check, use the shared procedure in [TRAINER-CHECK.md](TRAINER-CHECK.md).

## Historical transfer records

Cross-LoRA and Trans-LoRA are retired. Existing adapters and historical records remain available, subject to their approval status. See [retirement and upgrade guidance](RETIREMENT.md).

To run a disposable CPU reference fixture that trains an SFT adapter, imports an adapter, and evaluates paired comparisons, use a new directory:

```sh
uv run --locked --extra ml python scripts/check_sft_import.py .local/sft-import-check
```

The fixture uses generated tiny models and examples. Its scores verify execution and matching, not task quality.
