"""Command input models shared by both transports. Connectors validate nested presets."""

from functools import lru_cache

from pydantic import ConfigDict, create_model

from .store import actions

INTERNAL = {
    "benchmark_trial",
    "benchmark_score_judge",
    "factory_train",
    "trans_kit_job",
    "trans_run",
    "conversion_job",
}
FIELDS = {}


def define(names, signature):
    for name in names.split():
        FIELDS[name] = signature


define("trial_detail", "id")
define("benchmark_isolation_probe", "base_id adapter_a adapter_b ?prompt ?tolerance")
define("events", "?after ?job_id")
define("jobs records audit catalog_list", "?offset ?limit ?kind")
define(
    "catalog_get catalog_verify catalog_evict watch_scan runtime_preview runtime_probe runtime_retire checkpoints profile_test profile_disable job",
    "id",
)
define("control experiment_control", "id action")
define("catalog_bind_base", "id base_id")
define("catalog_preview", "path kind ?name ?linked")
define("catalog_import", "path kind expected_digest ?name ?linked")
define("hub_preview", "repo_id ?revision ?repo_type ?files ?token_env ?kind")
define("hub_download", "preview ?high_performance")
define("publication_preview", "asset_id repo_id ?branch ?token_env")
define("publication_submit", "preview")
define(
    "watch_save",
    "name cron ?id ?timezone ?kinds ?filters ?limit ?reviewer ?query ?enabled",
)
define("finding_disposition", "id disposition")
define("worker_probe", "worker_id")
define("runtime_install", "id digest")
define("runtime_score", "id inputs")
define("runtime_advice", "id profile_id")
define("data_tokens", "data_id base_id ?index ?max_length")
define("data_inspect", "dataset_id ?mapping ?file ?group_field")
define(
    "data_prepare",
    "dataset_id expected_digest ?mapping ?file ?group_field ?seed ?drop_invalid ?deduplicate ?validation_fraction",
)
define("mix_create", "items ?name ?draws ?seed")
define("specialist_create", "?name ?objective ?mix_id ?source_adapter_id")
define(
    "factory_preview factory_launch",
    "target_ids ?method ?mix_id ?specialist_id ?source_adapter_id ?source_base_id ?kit_id ?preset ?cross_mapping ?settings ?seeds ?variations ?prepare_kit ?authorised_retention ?expected_digest",
)
define(
    "conversion_preview conversion_launch",
    "base_id adapter_id method ?dtype ?expected_digest",
)
define("recover_training", "id step digest mode")
define("trans_kit_export transfer_kit_inspect", "kit_id")
define(
    "trans_kit_preview trans_kit_prepare",
    "source_base_id source_adapter_id data_id authorised_retention ?settings ?expected_digest",
)
define(
    "trans_kit_import_preview trans_kit_import",
    "path source_base_id source_adapter_id authorised_retention validation_cases ?expected_digest",
)
define(
    "trans_preview trans_launch",
    "kit_id target_ids ?settings ?generator_id ?preset ?expected_digest",
)
define("benchmark_workload_create", "name cases ?mode")
define("benchmark_multiple_choice_import", "name release split cases")
define(
    "analysis_comparison", "experiment_id ?group_by ?baseline ?filters ?direct_adapter"
)
define(
    "benchmark_preview benchmark_freeze",
    "bases engines workloads ?adapters ?harnesses ?generation_presets ?seeds ?repetitions ?combination ?include ?exclude ?expected_manifest_hash",
)
define("benchmark_launch", "id ?job_budget")
define("benchmark_probe", "base_id adapter_id ?prompt ?engine_id")
define("benchmark_isolation_failure", "base_id adapter_id evidence")
define(
    "benchmark_comparison benchmark_export", "id ?filters ?baseline ?group_by ?format"
)
define(
    "benchmark_view_save",
    "experiment_id ?name ?layout ?baseline ?metric ?visualisation",
)
define("benchmark_score", "trial_id ?rule")
define("worker_score_preview worker_score", "worker_id trial_id ?rule ?digest")
define("profile_save", "name model role endpoint allow limit timeout ?token_env")
define("cleanup_preview", "before")
define("cleanup", "before review")

TYPES = {}
for kind, fields in [
    (
        list,
        "bases engines workloads adapters harnesses generation_presets seeds variations include exclude cases validation_cases items cross_mapping target_ids kinds files group_by",
    ),
    (dict, "preview inputs layout preset settings mapping rule filters review"),
    (int, "limit after offset seed draws index max_length step repetitions job_budget"),
    (
        bool,
        "linked prepare_kit high_performance allow enabled drop_invalid deduplicate authorised_retention",
    ),
    (float, "validation_fraction timeout before tolerance"),
    (object, "evidence"),
]:
    TYPES.update(dict.fromkeys(fields.split(), kind))


@lru_cache(None)
def model(name):
    fields = {}
    for item in FIELDS.get(name, "").split():
        key = item.lstrip("?")
        kind = TYPES.get(key, str)
        fields[key] = (kind | None, None) if item.startswith("?") else (kind, ...)
    return create_model(
        "".join(word.title() for word in name.split("_")) + "Input",
        __config__=ConfigDict(extra="allow", strict=True),
        **fields,
    )


def public_actions():
    return {k: v for k, v in actions().items() if k not in INTERNAL}
