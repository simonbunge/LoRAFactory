"""Execute a coordinator-assigned, reviewed operation on this worker.

Commands go through the same services as the local application. A job can
transfer only its assigned assets and can run only its own child jobs.
"""

import hashlib
import json
import os
import re
from pathlib import Path

from . import worker_files
from .catalog import Catalog, manifest
from .schemas import model
from .store import encode

OPERATIONS = frozenset(
    """runtime_recipes runtime_preview runtime_install runtime_probe runtime_retire
    runtime_score engine_releases engine_pin_release engine_install_preview engine_install
    engine_preview engine_start engine_save engine_stop engine_restart engine_delete
    engine_uninstall_preview engine_uninstall engine_list engine_logs factory_preview
    factory_launch trans_kit_preview trans_kit_prepare trans_preview trans_launch
    benchmark_probe benchmark_isolation_probe benchmark_preview benchmark_freeze
    benchmark_launch conversion_preview conversion_launch data_tokens recover_training
    stage_assets""".split()
)

INPUT_KINDS = frozenset(
    {
        "prepared_data",
        "training_mix",
        "specialist",
        "transfer_kit",
        "benchmark_workload",
        "preset",
    }
)
OUTPUT_KINDS = frozenset(
    {
        "factory_batch",
        "transfer_kit",
        "transfer_stage",
        "derived_dataset",
        "benchmark_experiment",
        "benchmark_result",
        "benchmark_score_pass",
        "benchmark_probe",
        "benchmark_isolation_probe",
        "benchmark_isolation_failure",
        "installation",
        "engine_installation",
        "engine_server",
        "engine_asset_pin",
    }
)
_ID = re.compile(r"^[0-9a-f]{32}$")
_SECRET_FIELDS = {
    "token",
    "password",
    "secret",
    "api_key",
    "authorization",
    "credential",
}


def _clean(value):
    if isinstance(value, str):
        for key, secret in os.environ.items():
            if (
                key.startswith("LF_CREDENTIAL_")
                or key.endswith(("_TOKEN", "_PASSWORD", "_SECRET", "_API_KEY"))
            ) and len(secret) > 3:
                value = value.replace(secret, "[redacted]")
        return value
    if isinstance(value, list):
        return [_clean(item) for item in value]
    if isinstance(value, dict):
        return {
            key: "[redacted]"
            if isinstance(key, str) and key.lower() in _SECRET_FIELDS
            else _clean(item)
            for key, item in value.items()
        }
    return value


def _input_records(store, rows):
    if not isinstance(rows, list):
        raise ValueError("Worker inputs must be a list")
    seen = set()
    with store.db(True) as db:
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("Invalid worker input record")
            uid, kind = row.get("id"), row.get("kind")
            if (
                not isinstance(uid, str)
                or not uid
                or len(uid) > 256
                or not uid.isprintable()
                or kind not in INPUT_KINDS
            ):
                raise ValueError("Worker input has an invalid identity or kind")
            if uid in seen:
                raise ValueError("Worker inputs contain a duplicate identity")
            seen.add(uid)
            created = row.get("created")
            if type(created) not in (int, float) or created < 0:
                raise ValueError("Worker input is missing its creation time")
            value = encode(row)
            old = db.execute(
                "SELECT kind,data FROM records WHERE id=?", (uid,)
            ).fetchone()
            if old and (old["kind"] != kind or old["data"] != value):
                raise ValueError("A different record already uses the worker input ID")
            if not old:
                db.execute(
                    "INSERT INTO records VALUES(?,?,?,?)", (uid, kind, created, value)
                )


def _records(store):
    return {row["id"]: row for kind in OUTPUT_KINDS for row in store.list(kind)}


def _job_ids(response, store):
    candidates = []
    if isinstance(response, dict):
        if response.get("action") and response.get("id"):
            candidates.append(response["id"])
        item = response.get("job")
        if isinstance(item, dict) and item.get("id"):
            candidates.append(item["id"])
        for item in response.get("jobs", []):
            candidates.append(item.get("id") if isinstance(item, dict) else item)
    unique = []
    for uid in candidates:
        if not isinstance(uid, str) or not _ID.fullmatch(uid):
            raise ValueError("Operation returned an invalid child job")
        store.job(uid)
        if uid not in unique:
            unique.append(uid)
    return unique


def _summary(job):
    payload = job.get("payload") or {}
    method = (payload.get("plan") or {}).get("method")
    return dict(
        id=job["id"],
        action=job["action"],
        status=job["status"],
        method=method,
        trial_id=payload.get("trial_id"),
        error=job.get("error"),
        result={
            k: v
            for k, v in (job.get("result") or {}).items()
            if k
            in (
                "passed",
                "evidence",
                "training",
                "projection",
                "trial_id",
                "score",
                "task_success",
                "cases",
                "kit_job_id",
                "kit_plan_digest",
                "kit_preparation_error",
                "derived_dataset_id",
                "adapter_id",
                "version",
                "status",
                "id",
            )
        },
    )


def _produced_assets(store, before, referenced, client, identity, job, cancel):
    catalog = Catalog(store)
    result = []
    for asset in catalog.list_assets():
        if asset["id"] in before and asset["id"] not in referenced:
            continue
        if cancel.is_set():
            raise ValueError("Worker attempt was cancelled before output upload")
        resolved = catalog.resolve_verified(asset["id"], asset["manifest_digest"])
        descriptor = {
            key: asset[key]
            for key in ("id", "kind", "name", "manifest", "manifest_digest", "metadata")
        }
        pointer = worker_files.upload_tree(client, identity, job, resolved["path"])
        if pointer.get("manifest") != descriptor["manifest"]:
            raise ValueError("Produced asset upload changed its manifest")
        result.append(dict(descriptor=descriptor, pointer=pointer))
    return result


def _result_ids(value):
    """Find durable outputs identified in a completed child result."""
    found = set()
    assets = set()

    def visit(item):
        if isinstance(item, list):
            for child in item:
                visit(child)
        elif isinstance(item, dict):
            if isinstance(item.get("kind"), str) and isinstance(item.get("id"), str):
                found.add(item["id"])
            for key in ("trial_id", "derived_dataset_id"):
                if isinstance(item.get(key), str):
                    found.add(item[key])
            found.update(x for x in item.get("stage_ids", []) if isinstance(x, str))
            asset = item.get("asset")
            if isinstance(asset, dict) and isinstance(asset.get("id"), str):
                assets.add(asset["id"])
            for child in item.values():
                if isinstance(child, (dict, list)):
                    visit(child)

    visit(value)
    return found, assets


def _checkpoints(store, children, client, identity, job, cancel):
    result = []
    for child in children:
        if child["action"] not in ("factory_train", "trans_run"):
            continue
        if child["action"] == "factory_train" and child["method"] != "direct_sft":
            continue
        location = "training" if child["action"] == "factory_train" else "transfers"
        base = store.root / location / child["id"]
        for entry in store.call("checkpoints", {"id": child["id"]})["items"]:
            if cancel.is_set():
                raise ValueError(
                    "Worker attempt was cancelled before checkpoint upload"
                )
            candidates = sorted(
                base.glob(f"attempt-*/checkpoints/{entry['step']}-{entry['digest']}"),
                reverse=True,
            )
            path = next(
                (
                    path
                    for path in candidates
                    if not path.is_symlink()
                    and manifest(path)["digest"] == entry["digest"]
                ),
                None,
            )
            if not path:
                raise ValueError("Reviewed checkpoint is no longer available")
            pointer = worker_files.upload_tree(client, identity, job, path)
            if pointer.get("manifest", {}).get("digest") != entry["digest"]:
                raise ValueError("Checkpoint changed during upload")
            result.append(dict(child_id=child["id"], **entry, pointer=pointer))
    return result


def _stage_artifacts(store, rows, client, identity, job, cancel):
    """Upload retained generation and teacher-label stage files for the centre."""
    result = []
    for row in rows:
        if row.get("kind") != "transfer_stage" or not row.get("artifact_path"):
            continue
        if cancel.is_set():
            raise ValueError("Worker attempt was cancelled before stage upload")
        path = Path(row["artifact_path"])
        if not path.is_absolute() or not path.is_relative_to(store.root):
            raise ValueError("Stage artifact is outside the worker workspace")
        path = worker_files._inside(store.root, *path.relative_to(store.root).parts)
        if not path.is_file() or path.is_symlink():
            raise ValueError("Stage artifact is unavailable")
        try:
            content = json.loads(path.read_text(encoding="utf-8"))
            stage_digest = hashlib.sha256(
                encode(content["result"]).encode()
            ).hexdigest()
        except (KeyError, ValueError, OSError, TypeError) as exc:
            raise ValueError("Stage artifact is malformed") from exc
        if stage_digest != content.get("result_digest") or stage_digest != row.get(
            "artifact_digest"
        ):
            raise ValueError("Stage artifact digest changed")
        pointer = worker_files.upload_tree(client, identity, job, path)
        if not pointer.get("is_file") or pointer.get("manifest") != manifest(path):
            raise ValueError("Stage artifact changed during upload")
        result.append(
            dict(
                record_id=row["id"],
                field="artifact_path",
                artifact_digest=row.get("artifact_digest"),
                pointer=pointer,
            )
        )
    return result


def _events(store, children):
    events = []
    truncated = False
    for child in children:
        cursor = 0
        while True:
            rows = store.events(cursor, child["id"])
            room = 5000 - len(events)
            events.extend(rows[:room])
            if len(rows) > room:
                truncated = True
                break
            if len(rows) < 500:
                break
            cursor = rows[-1]["id"]
        if truncated:
            break
    return events, truncated


def execute(client, identity, job, store, cancel):
    """Run a single authorized operation and transfer its durable outputs."""
    from .runner import run_once

    payload = job.get("payload") or {}
    operation = payload.get("operation")
    if operation not in OPERATIONS:
        raise ValueError("Unsupported remote operation")
    if cancel.is_set():
        raise ValueError("Worker attempt was cancelled")
    params = payload.get("params") or {}
    if not isinstance(params, dict):
        raise ValueError("Worker operation parameters must be an object")
    worker_files.download_assets(client, identity, job, store)
    _input_records(store, payload.get("inputs", []))
    before_assets = {asset["id"] for asset in Catalog(store).list_assets()}
    before_records = _records(store)
    actor = "remote:" + identity
    request_key = f"remote:{job['id']}:{job['attempt']}"
    if operation == "stage_assets":
        response = {"staged": [item["id"] for item in payload.get("assets", [])]}
    else:
        params = model(operation).model_validate(params).model_dump(exclude_unset=True)
        if operation == "benchmark_launch":
            with store.db() as db:
                repeated = db.execute(
                    "SELECT 1 FROM requests WHERE actor=? AND action=? AND key=?",
                    (actor, operation, request_key),
                ).fetchone()
                failed = db.execute(
                    """SELECT 1 FROM jobs WHERE action='benchmark_trial'
                       AND json_extract(payload,'$.experiment_id')=?
                       AND status IN ('failed','cancelled') LIMIT 1""",
                    (params["id"],),
                ).fetchone()
            if failed and not repeated:
                # A fresh, explicit launch retries unsuccessful trials only.
                # A retransmission of the same attempt cannot initiate a retry.
                store.call(
                    "experiment_control", {"id": params["id"], "action": "retry"}
                )
        response = store.command(operation, params, actor=actor, key=request_key)
    pending = _job_ids(response, store)
    children = []
    raw_children = []
    completed = set()
    while pending:
        if cancel.is_set():
            raise ValueError("Worker attempt was cancelled")
        uid = pending.pop(0)
        if uid in completed:
            continue
        child = store.job(uid)
        if child["status"] in ("queued", "blocked"):
            child = run_once(store, shutdown=cancel, only_id=uid)
            if not child:
                child = store.job(uid)
        if child["status"] not in ("succeeded", "failed", "cancelled", "paused"):
            raise ValueError(
                "Assigned child job is not executable: " + str(child["status"])
            )
        completed.add(uid)
        children.append(_summary(child))
        raw_children.append(child)
        # Child processes may enqueue further owned work, such as a requested
        # transfer-kit preparation. Never drain unrelated worker jobs.
        pending.extend(
            row["id"]
            for row in store.jobs()
            if row.get("parent") == uid and row["id"] not in completed
        )
    if cancel.is_set():
        raise ValueError("Worker attempt was cancelled")
    referenced_records, referenced_assets = set(), set()
    for child in raw_children:
        records, asset_ids = _result_ids(child.get("result"))
        referenced_records.update(records)
        referenced_assets.update(asset_ids)
        trial_id = (child.get("payload") or {}).get("trial_id")
        if child["action"] == "benchmark_trial" and child["status"] == "succeeded":
            if not trial_id:
                raise ValueError("Completed benchmark trial has no result identity")
            try:
                store.get(trial_id, "benchmark_result")
            except ValueError as exc:
                raise ValueError("Completed benchmark trial output is missing") from exc
            matching = [
                r
                for r in store.list("benchmark_score_pass")
                if r.get("trial_id") == trial_id
            ]
            if not matching:
                raise ValueError("Completed benchmark score output is missing")
            referenced_records.add(trial_id)
            referenced_records.update(r["id"] for r in matching)
    assets = _produced_assets(
        store, before_assets, referenced_assets, client, identity, job, cancel
    )
    checkpoints = _checkpoints(store, children, client, identity, job, cancel)
    records = [
        row
        for uid, row in _records(store).items()
        if before_records.get(uid) != row or uid in referenced_records
    ]
    artifacts = _stage_artifacts(store, records, client, identity, job, cancel)
    events, events_truncated = _events(store, children)
    result = dict(
        response=response,
        children=children,
        records=records,
        assets=assets,
        checkpoints=checkpoints,
        artifacts=artifacts,
        events=events,
        events_truncated=events_truncated,
    )
    failures = [child for child in children if child["status"] != "succeeded"]
    if failures:
        result["error"] = "; ".join(
            f"{child['action']} {child['id']} {child['status']}: {child.get('error') or 'no details'}"
            for child in failures
        )
    return _clean(result)
