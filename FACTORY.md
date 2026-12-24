# Factory and transfer connector

The Factory uses catalogue asset IDs. Local source assets must have a verified, unchanged replica. Preparation preserves source row numbers and hashes, mapping, explicit rejected rows, and a reproducible split. JSON, JSONL, CSV, and Parquet are accepted. Parquet requires the optional ML dependencies. The prepared SFT representation supports prompt/completion pairs or role-based conversations ending in an assistant response. Its assistant loss mask applies to the final completion. It does not yet support training on all assistant turns, custom token templates or tool roles. Use `data_tokens` with `base_id`, `data_id`, `index` and `max_length` to inspect the actual mask and truncation.

`data_inspect` accepts `dataset_id` and an optional `mapping` with `prompt`, `completion`, `input` or `messages` field names. Its digest binds the inspection. `data_prepare` accepts the same inputs, `expected_digest`, optional `drop_invalid`, `deduplicate`, `validation_fraction`, `seed`, and `group_field`. Invalid rows require an explicit decision. `mix_create` accepts `items` with `data_id` and positive `weight`, plus `draws` and `seed`. Training and validation hashes must not overlap. `specialist_create` accepts `name`, `objective`, and `mix_id` or `source_adapter_id`.

## Where jobs run and when outputs become available

Choose the machine with **Run on** before previewing the job. A regular user selects an active worker registered to their account. Administrators can also choose the main node. Each new adapter goes to **Approvals** after verification. An administrator must release it before it can be used for transfers, activation probes, benchmarking or publication. Review benchmark trials separately. For training multiple specialists on one base, see [Bulk jobs and dependent benchmarks](DISTRIBUTED.md#bulk-server-campaigns).

For Direct SFT, `prepare_kit=true` requires `authorised_retention=true`. Supply optional discriminator settings in `kit_settings`. The reviewed plan identifies the first prepared data slice of the chosen mix. Its training split needs at least two inputs. The follow-up stays on the same machine and waits for approval of the exact adapter. Rejection cancels the follow-up. If kit preparation fails after release, the adapter remains available.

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

## Transfer

`trans_kit_preview` accepts `data_id`, `source_base_id`, `source_adapter_id`, `authorised_retention: true`, and optional `settings`. The selected adapter must be bound to the source base. `trans_kit_prepare` submits the reviewed plan when supplied its `expected_digest`. The kit retains authorised demonstrations, data hashes, generated negative examples, a trained logistic bag-of-words discriminator, decision rule and held-out validation evidence. This small classifier is a real trained classifier, and its reported validation accuracy is only evidence for the supplied examples.

`trans_preview` accepts `kit_id`, `target_ids`, an optional `generator_id`, a target training `preset` with `selection=final`, and `settings` containing `desired`, `budget`, `seed`, `threshold`, and token limits. The target is the generator when no other local generator is selected. `trans_launch` requires the reviewed `expected_digest`. `factory_preview` and `factory_launch` also dispatch Trans-LoRA requests with a kit. The default acceptance threshold is 0.5. The plan freezes hashes of all currently registered benchmark workloads. Filtered synthetic inputs are checked against those hashes and retained source and validation input hashes, then labelled by the pinned source base and adapter, and used to train a fresh target adapter. Teacher outputs that reach the token limit are recorded as truncated and excluded by default. The operator can explicitly set `allow_truncated_teacher` when retaining those outputs is appropriate. The accepted teacher-labelled rows form a hashed derived dataset, and generation, labelling and target training have separate retained stage records. Stages and counts remain in the managed data directory. Each job keeps hashes of stage inputs and outputs, and a same-job retry can reuse verified stages. A budget shortfall pauses the job, reports the shortfall, and retains the verified generation stage. Resuming the unchanged job reuses the stage and pauses again if the quota is still unmet. A new job with a different budget does not yet reuse the old job's candidates. The current model connector does not record billed cost or model memory peaks.

`trans_kit_export` returns a JSON object containing private demonstrations, classifier weights and provenance. Treat it as private data. Save it inside the imports directory to use `trans_kit_import_preview`, which accepts `path`, source IDs, `authorised_retention: true`, and independent `validation_cases` of `{text, expected}` where expected is 0 or 1. The source and adapter content hashes must match. The import preview displays measured independent validation accuracy. `trans_kit_import` requires its `expected_digest`. This validation checks the imported classifier on provided examples and does not prove its provenance or general performance.

The trained target adapter records its target, source teacher, kit, method, training step, plan digest and sample counts. The default publication bundle must exclude the private kit, examples, teacher outputs and optimiser state.

To reproduce a small end-to-end local comparison, run the following from the project root with a fresh output directory. The first run of `uv` needs package registry access or a populated cache.

```sh
uv run --locked --extra ml python scripts/check_three_methods.py .local/three-method-check
```

The script explicitly selects the portable CPU reference trainer, generates random tiny GPT-2 fixtures, trains a source adapter and target direct-SFT adapter, projects a Cross-LoRA adapter, prepares a Trans-LoRA kit and trains a target adapter, probes all three, and runs one held-out case for each of four cells over three repetitions. It checks that the newly produced adapters and measured trials are private, reviews the exact outputs of its own fixture jobs, and records the frozen plan and comparison in `evidence.json`. The script selects a deliberately permissive 0.00001 discriminator threshold and allows truncated teacher outputs to exercise this random fixture. This setting does not establish the default task-membership decision rule or meaningful task quality. The fixture is a technical smoke test and its scores are not representative of a real task.

After the three-method check, run the next command with the same output directory to export and independently validate a kit, remove the original prepared data and dataset replica, check a budget shortfall and same-job resume, and transfer to both tiny targets after removing the source data.

```sh
uv run --locked --extra ml python scripts/check_trans_reuse.py .local/three-method-check
```

The two retained evidence summaries are `evidence/three-methods.json` and `evidence/trans-reuse.json`. The original fixture data is disposable. These checks use a permissive filter and explicitly accept truncated teacher completions. They establish technical execution and lineage for the exact fixtures only.
