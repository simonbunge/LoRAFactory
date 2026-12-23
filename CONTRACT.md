# Shared service interface

Open the local root to obtain the owner cookie. Web actions use POST /api/{action} with a JSON body. GET /api/state returns the workspace summary. GET /api/events?after=0 returns server-sent events and accepts Last-Event-ID. The events command supports polling by job ID and cursor. A background submission returns immediately with an ID or job list. Read the job and its attempts through the job command.

The Streamable HTTP endpoint is /mcp. Each public action is a separate FastMCP tool with a typed params object. The optional request_key or HTTP Idempotency-Key header deduplicates the same actor, action and body. A conflicting body is rejected. Tool listings reflect configured permissions. The web owner and MCP tools use the same command handlers. A disconnected client can resume monitoring from the recorded job ID. The bridge needs the same bearer token as a direct client.

For example, use the catalog_preview tool with arguments like the following, substituting an actual directory under imports.

```json
{"params":{"kind":"model","path":"/absolute/workspace/imports/model"}}
```

Pass the same fields and preview.manifest.digest as expected_digest to catalog_import, with request_key outside params. Factory and transfer plans similarly bind expected_digest. Experiments use expected_manifest_hash. Publication requires the complete reviewed preview and the publish scope.

## Navigation and capability checks

| Screen | Related capabilities | Verification |
|---|---|---|
| Overview | State, storage, jobs, finding counts through discovery | tests/browser_app_check.py, tests/test_service.py |
| Discover | Watches, scans, review, findings, Hub preview and download | tests/test_catalog.py, tests/test_transfers.py |
| Library | Browse, import, verify, bind, inspect lineage and evict | tests/test_catalog.py, tests/test_service.py |
| Runtimes | Workers, recipe preview, installation, probing, conversion and retirement | tests/test_workers.py, tests/test_service.py, tests/test_conversion.py, tests/test_trainer_runtime.py, scripts/check_unsloth.py |
| Factory | Prepare data, define a specialist, train, transfer, inspect and recover | tests/test_factory.py, tests/test_validation.py, tests/test_cross_integration.py, scripts/check_three_methods.py, scripts/check_trans_reuse.py, tests/test_unsloth_plans.py, tests/browser_unsloth_check.py |
| Workloads | Custom cases, local multiple-choice release, performance and scoring | tests/test_benchmark.py, scripts/check_performance.py |
| Experiments | Eligibility and exclusions, freeze, dispatch, clone, pause and retry | tests/test_experiments.py, tests/browser_comparison_check.py |
| Results | Saved layouts, retained cases, secondary scoring, metrics and exports | tests/test_analysis.py, tests/test_benchmark.py, tests/browser_comparison_check.py |
| Jobs | Events, controls, attempts and checkpoints | tests/test_service.py, scripts/check_recovery.py, scripts/check_transport.py |
| Publish | Reviewed manifest, conditional commit and conflict recovery | tests/test_catalog.py with simulated provider |
| Settings | Optional connections, profiles, storage, cleanup and worker inspection | tests/test_profiles.py, tests/test_workers.py, tests/test_backup.py |

These references identify the exercised paths. Some controls have only navigation or service-level coverage. See SUPPORT.md for limits.

## Command index

Fields with ? are optional. The connector validates method-specific fields within the supplied objects. Additional options are documented in CATALOG.md and FACTORY.md.

| Command | Scope | Common parameters |
|---|---|---|
| `actions` | read | — |
| `analysis_comparison` | read | experiment_id ?group_by ?baseline ?filters ?direct_adapter |
| `audit` | admin | ?offset ?limit ?kind |
| `benchmark_comparison` | read | id ?filters ?baseline ?group_by ?format |
| `benchmark_export` | read | id ?filters ?baseline ?group_by ?format |
| `benchmark_freeze` | write | bases engines workloads ?adapters ?harnesses ?generation_presets ?seeds ?repetitions ?combination ?include ?exclude ?expected_manifest_hash |
| `benchmark_isolation_failure` | write | base_id adapter_id evidence |
| `benchmark_isolation_probe` | run | base_id adapter_a adapter_b ?prompt ?tolerance |
| `benchmark_launch` | run | id ?job_budget |
| `benchmark_multiple_choice_import` | write | name release split cases |
| `benchmark_preview` | read | bases engines workloads ?adapters ?harnesses ?generation_presets ?seeds ?repetitions ?combination ?include ?exclude ?expected_manifest_hash |
| `benchmark_probe` | run | base_id adapter_id ?prompt ?engine_id |
| `benchmark_score` | write | trial_id ?rule |
| `benchmark_view_save` | write | experiment_id ?name ?layout ?baseline ?metric ?visualisation |
| `benchmark_views` | read | — |
| `benchmark_workload_create` | write | name cases ?mode |
| `catalog_bind_base` | write | id base_id |
| `catalog_evict` | delete | id |
| `catalog_get` | read | id |
| `catalog_import` | run | path kind expected_digest ?name ?linked |
| `catalog_list` | read | ?offset ?limit ?kind |
| `catalog_preview` | read | path kind ?name ?linked |
| `catalog_verify` | write | id |
| `checkpoints` | read | id |
| `cleanup` | admin | before review |
| `cleanup_preview` | admin | before |
| `control` | run | id action |
| `conversion_launch` | run | base_id adapter_id method ?dtype ?expected_digest |
| `conversion_preview` | read | base_id adapter_id method ?dtype ?expected_digest |
| `data_inspect` | read | dataset_id ?mapping ?file ?group_field |
| `data_prepare` | write | dataset_id expected_digest ?mapping ?file ?group_field ?seed ?drop_invalid ?deduplicate ?validation_fraction |
| `data_tokens` | read | data_id base_id ?index ?max_length |
| `events` | read | ?after ?job_id |
| `experiment_control` | run | id action |
| `factory_launch` | run | target_ids ?method ?mix_id ?specialist_id ?source_adapter_id ?source_base_id ?kit_id ?preset ?cross_mapping ?settings ?seeds ?variations ?prepare_kit ?authorised_retention ?expected_digest |
| `factory_preview` | read | target_ids ?method ?mix_id ?specialist_id ?source_adapter_id ?source_base_id ?kit_id ?preset ?cross_mapping ?settings ?seeds ?variations ?prepare_kit ?authorised_retention ?expected_digest |
| `finding_disposition` | write | id disposition |
| `finding_list` | read | — |
| `hub_download` | run | preview ?high_performance |
| `hub_preview` | read | repo_id ?revision ?repo_type ?files ?token_env ?kind |
| `job` | read | id |
| `jobs` | read | ?offset ?limit ?kind |
| `mix_create` | write | items ?name ?draws ?seed |
| `profile_disable` | admin | id |
| `profile_save` | admin | name model role endpoint allow limit timeout ?token_env |
| `profile_test` | admin | id |
| `publication_preview` | read | asset_id repo_id ?branch ?token_env |
| `publication_submit` | publish | preview |
| `records` | read | ?offset ?limit ?kind |
| `recover_training` | run | id step digest mode |
| `runtime_advice` | admin | id profile_id |
| `runtime_install` | admin | id digest |
| `runtime_preview` | read | id |
| `runtime_probe` | admin | id |
| `runtime_recipes` | read | — |
| `runtime_retire` | admin | id |
| `runtime_score` | run | id inputs |
| `specialist_create` | write | ?name ?objective ?mix_id ?source_adapter_id |
| `state` | read | — |
| `storage` | read | — |
| `trans_kit_export` | read | kit_id |
| `trans_kit_import` | write | path source_base_id source_adapter_id authorised_retention validation_cases ?expected_digest |
| `trans_kit_import_preview` | read | path source_base_id source_adapter_id authorised_retention validation_cases ?expected_digest |
| `trans_kit_prepare` | run | source_base_id source_adapter_id data_id authorised_retention ?settings ?expected_digest |
| `trans_kit_preview` | read | source_base_id source_adapter_id data_id authorised_retention ?settings ?expected_digest |
| `trans_launch` | run | kit_id target_ids ?settings ?generator_id ?preset ?expected_digest |
| `trans_preview` | read | kit_id target_ids ?settings ?generator_id ?preset ?expected_digest |
| `transfer_kit_inspect` | read | kit_id |
| `trial_detail` | read | id |
| `watch_list` | read | — |
| `watch_save` | write | name cron ?id ?timezone ?kinds ?filters ?limit ?reviewer ?query ?enabled |
| `watch_scan` | run | id |
| `watch_toggle` | write | — |
| `worker_probe` | run | worker_id |
| `worker_score` | admin | worker_id trial_id ?rule ?digest |
| `worker_score_preview` | admin | worker_id trial_id ?rule ?digest |
| `workers` | read | — |
