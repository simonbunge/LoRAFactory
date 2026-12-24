"""Compatibility boundary for pre-0.5.1 production requests and frozen jobs."""

import json

RETIRED_ACTIONS = frozenset(
    """trans_kit_preview trans_kit_prepare trans_kit_import_preview trans_kit_import
       trans_preview trans_launch trans_kit_job trans_run""".split()
)
MESSAGE = (
    "Cross-LoRA and Trans-LoRA production and kit preparation are retired. "
    "Existing adapters remain benchmarkable. Review a new Direct SFT plan to train."
)


def _legacy_plan(p):
    if not isinstance(p, dict):
        return False
    return (
        p.get("method") in ("cross_lora", "trans_lora")
        or p.get("production_method") in ("cross_lora", "trans_lora")
        or any(
            p.get(k)
            for k in (
                "prepare_kit",
                "kit_preparation",
                "kit_settings",
                "kit_id",
                "source_adapter_id",
                "source_base_id",
                "cross_mapping",
            )
        )
    )


def reason(action, params):
    """Only inspect production requests. Legacy provenance is valid benchmark input."""
    if not isinstance(action, str):
        return None
    if action in RETIRED_ACTIONS:
        return MESSAGE
    if not isinstance(params, dict):
        return None
    if action in ("remote_preview", "remote_execute"):
        action, params = params.get("operation"), params.get("params") or {}
        if isinstance(action, str) and action in RETIRED_ACTIONS:
            return MESSAGE
        if not isinstance(params, dict):
            return None
    if action in (
        "factory_preview",
        "factory_launch",
        "factory_train",
        "campaign_preview",
        "campaign_submit",
    ):
        if any(_legacy_plan(params.get(k)) for k in ("plan", "preset")) or _legacy_plan(
            params
        ):
            return MESSAGE
        for field in ("variations", "entries"):
            rows = params.get(field)
            if isinstance(rows, list) and any(
                _legacy_plan(row)
                or (isinstance(row, dict) and _legacy_plan(row.get("preset")))
                for row in rows
            ):
                return MESSAGE
    return None


def reject(action, params):
    message = reason(action, params)
    if message:
        raise ValueError(message)


def queued_reason(db, job):
    payload = job["payload"]
    if (
        job["action"] == "remote_execute"
        and payload.get("operation") == "recover_training"
    ):
        # A frozen remote recovery contains only the worker-local child ID.
        # Resolve its original assignment before offering it to an older worker.
        child = payload.get("params", {}).get("id")
        for row in db.execute(
            """SELECT j.payload FROM jobs j, json_each(j.result,'$.checkpoints') AS c
               WHERE j.worker=? AND j.action='remote_execute'
                 AND json_extract(c.value,'$.child_id')=?""",
            (job["worker"], child),
        ):
            if reason("remote_execute", json.loads(row[0])):
                return MESSAGE
    return reason(job["action"], payload)


def cancel_pending(store):
    """Upgrade stopped local and offline remote queues, once per pending job."""
    with store.db(True) as db:
        rows = db.execute(
            """SELECT id,action,payload,worker FROM jobs
               WHERE status IN ('queued','blocked','paused')"""
        ).fetchall()
        for row in rows:
            job = dict(row)
            job["payload"] = json.loads(job["payload"])
            message = queued_reason(db, job)
            if message:
                cancel(store, db, job["id"], message)


def cancel(store, db, uid, message):
    import time

    db.execute(
        "UPDATE jobs SET status='cancelled',message=?,updated=? WHERE id=?",
        (message, time.time(), uid),
    )
    store.event(db, uid, message)
