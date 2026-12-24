"""Central review, dispatch and acceptance of remote work."""

import json

from . import access, hardware, retirement, users
from .benchmark import digest
from .catalog import Catalog
from .store import Conflict, encode
from .system import workers

ACTIONS = {
    "remote_preview": "admin",
    "remote_execute": "admin",
    "remote_inventory": "read",
}


def inventory(store, identity):
    with store.db() as db:
        row = db.execute(
            "SELECT data FROM worker_inventory WHERE identity=?", (identity,)
        ).fetchone()
    return json.loads(row[0]) if row else {}


def handle(store, action, p):
    if action == "remote_inventory":
        return inventory(store, p["worker_id"])
    review = preview(store, p)
    if action == "remote_preview":
        return review
    if not review["eligible"]:
        raise ValueError(", ".join(review["reasons"]))
    if review["digest"] != p.get("digest"):
        raise Conflict(
            "Worker, configuration or inputs changed. Review the transfer again."
        )
    return store.enqueue(action, review["outbound"])


def _inputs(store, op, params):
    """Resolve only the explicit roots of a permitted operation's input graph."""
    assets, records = {}, {}

    def record(kind, uid):
        if uid and uid not in records:
            row = store.get(uid, kind)
            records[uid] = row
            if kind == "specialist":
                record("training_mix", row.get("mix_id"))
            elif kind == "training_mix":
                for part in row["items"]:
                    record("prepared_data", part["data_id"])

    def asset(uid):
        if not uid or uid in assets:
            return
        row = Catalog(store).get_asset(uid)
        replica = next((r for r in row["replicas"] if r["status"] == "verified"), None)
        if not replica:
            raise ValueError(f"Verify an available replica of {uid} before sending it")
        assets[uid] = {
            key: row[key]
            for key in ("id", "kind", "manifest_digest", "manifest", "metadata", "name")
        }
        assets[uid]["replica_id"] = replica["id"]
        if op in ("benchmark_preview", "benchmark_freeze") and row["metadata"].get(
            "mix_id"
        ):
            record("training_mix", row["metadata"]["mix_id"])

    def uid(item):
        return item["id"] if isinstance(item, dict) else item

    for key in (
        "model_id",
        "adapter_id",
        "base_id",
        "adapter_a",
        "adapter_b",
        "dataset_id",
    ):
        asset(params.get(key))
    for key in ("asset_ids", "target_ids", "bases", "adapters"):
        for item in params.get(key) or []:
            asset(uid(item))
    for key, kind in (
        ("data_id", "prepared_data"),
        ("specialist_id", "specialist"),
        ("mix_id", "training_mix"),
    ):
        record(kind, params.get(key))
    for item in params.get("workloads") or []:
        record("benchmark_workload", uid(item))
    summaries = []
    for row in records.values():
        summaries.append(
            dict(
                kind=row["kind"],
                id=row["id"],
                name=row.get("name", ""),
                digest=digest(row),
                rows=sum(
                    len(row.get(key) or [])
                    for key in (
                        "train",
                        "validation",
                        "cases",
                        "items",
                    )
                ),
            )
        )
    return list(assets.values()), summaries


def _requirements(params, requested):
    req = dict(requested or {})
    unknown = set(req) - {
        "cpu",
        "ram",
        "disk",
        "gpu",
        "gpu_memory",
        "device",
        "backend",
        "accelerator_ids",
        "platform",
    }
    if unknown:
        raise ValueError("Unknown requirements " + ", ".join(sorted(unknown)))
    device = (params.get("preset") or {}).get("device")
    if device:
        if any(req.get(k) and req[k] != device for k in ("device", "backend")):
            raise ValueError("Device requirement conflicts with training preset")
        req["device"] = device
    return req


def preview(store, p):
    from .schemas import model
    from .worker_operations import OPERATIONS

    op = p["operation"]
    params = p["params"]
    retirement.reject(op, params)
    if op not in OPERATIONS or not isinstance(params, dict):
        raise ValueError("Unsupported remote operation or parameters")
    if op == "stage_assets":
        if (
            set(params) != {"asset_ids"}
            or not isinstance(params["asset_ids"], list)
            or not params["asset_ids"]
        ):
            raise ValueError("Provide a list of asset_ids")
    else:
        schema = model(op)
        parsed = schema.model_validate(params)
        if parsed.model_extra:
            raise ValueError(
                "Unexpected remote parameters " + ", ".join(parsed.model_extra)
            )
    if op in (
        "factory_launch",
        "conversion_launch",
    ) and not params.get("expected_digest"):
        raise ValueError("Review a worker-specific preview first")
    if op == "benchmark_freeze" and not params.get("expected_manifest_hash"):
        raise ValueError("Review the benchmark manifest first")
    requested = p["worker_id"]
    req = _requirements(params, p.get("requirements"))
    candidates = []
    for worker in workers(store):
        if worker["id"] == "local" or requested not in ("auto", worker["id"]):
            continue
        if access.user_id() and not access.owns(store, worker["id"]):
            if requested != "auto":
                raise PermissionError("Choose your own worker")
            continue
        reasons = hardware.eligible(worker, req)
        if worker["status"] != "online":
            reasons.append("Worker is offline")
        if op not in worker.get("capabilities", []):
            reasons.append("Worker does not offer " + op)
        if op == "benchmark_launch":
            experiment = store.get(params["id"], "benchmark_experiment")
            if experiment.get("remote_worker") != worker["id"]:
                reasons.append("Choose the worker that froze this experiment")
            elif experiment.get("remote_snapshot") != worker["snapshot_id"]:
                reasons.append("Worker snapshot changed. Freeze a new experiment.")
        if op == "recover_training":
            matching = [
                j
                for j in store.jobs()
                if j["worker"] == worker["id"]
                and j["action"] == "remote_execute"
                and any(
                    c["child_id"] == params["id"]
                    and c["step"] == params["step"]
                    and c["digest"] == params["digest"]
                    and params["mode"] in c["modes"]
                    for c in (j.get("result") or {}).get("checkpoints", [])
                )
            ]
            for source in matching:
                original = source["payload"]
                retirement.reject(
                    original.get("operation", ""), original.get("params") or {}
                )
            if not matching:
                reasons.append("Select a retained checkpoint from this worker")
        candidates.append((worker, reasons))
    if not candidates:
        raise ValueError("No such remote worker. Check in first.")
    # Prefer an idle eligible worker, then use a stable tie-breaker.
    busy = {j["worker"] for j in store.jobs() if j["status"] == "running"}
    worker, reasons = min(
        candidates,
        key=lambda item: (bool(item[1]), item[0]["id"] in busy, item[0]["id"]),
    )
    assets, records = _inputs(store, op, params)
    outbound = dict(
        worker_id=worker["id"],
        snapshot_id=worker["snapshot_id"],
        operation=op,
        params=params,
        requirements=req,
        assets=assets,
        records=records,
        user_id=worker.get("user_id"),
    )
    return dict(
        outbound=outbound,
        digest=digest(outbound),
        eligible=not reasons,
        reasons=reasons,
        candidates={w["id"]: errors for w, errors in candidates},
        bytes=sum(a["manifest"]["size"] for a in assets),
    )


def prepare_claim(store, worker, job):
    from . import accounts

    if job["actor"].startswith(("user:", "admin:")):
        profile = accounts.profile(store, job["actor"])
        if profile["role"] == "user" and (
            profile["id"] != users.owner_id(store, worker["id"])
            or job["payload"]["operation"] not in access.MEMBER_OPERATIONS
        ):
            raise PermissionError("Worker assignment is no longer authorized")
    payload = job["payload"]
    reasons = hardware.eligible(worker, payload["requirements"])
    if worker.get("user_id") != payload.get("user_id") or payload[
        "operation"
    ] not in worker.get("capabilities", []):
        reasons.append("Worker identity or capabilities changed")
    if reasons:
        raise ValueError(", ".join(reasons))
    inputs = []
    for item in payload["records"]:
        row = store.get(item["id"], item["kind"])
        if digest(row) != item["digest"]:
            raise ValueError("Input revision changed. Review the transfer again.")
        inputs.append(row)
    payload["inputs"] = inputs


def _expected_trials(exp):
    return {
        digest({"experiment": exp["id"], "cell": cell["id"], "repetition": i}): (
            cell,
            i,
            seed,
        )
        for cell in exp["plan"]["cells"]
        if cell["eligible"]
        for i, seed in enumerate(exp["plan"]["seeds"])
    }


def accept(store, job, report, pending):
    """Prepare files first. Commit metadata and credits with the fenced attempt."""
    import re
    import uuid

    from . import worker_files
    from .worker_operations import OUTPUT_KINDS

    payload = job["payload"]
    retirement.reject("remote_execute", payload)
    op, params = payload["operation"], payload["params"]
    worker = job["worker"]
    provenance = {"remote_worker": worker, "remote_snapshot": payload["snapshot_id"]}
    if not isinstance(report, dict) or not isinstance(report.get("response"), dict):
        raise ValueError("Malformed worker result")
    response = report["response"]
    children = report.get("children", [])
    records = report.get("records", [])
    saved = []
    credits = []
    training = op in ("factory_launch", "recover_training")
    allowed_assets = training or op == "conversion_launch"
    if report.get("assets") and not allowed_assets:
        raise ValueError("This operation cannot return assets")
    if report.get("checkpoints") and not training:
        raise ValueError("This operation cannot return checkpoints")
    seen = set()

    def check_id(uid):
        if (
            not isinstance(uid, str)
            or not re.fullmatch(r"[0-9a-f]{32}(?:[0-9a-f]{32})?", uid)
            or uid in seen
        ):
            raise ValueError("Invalid or duplicate result identity")
        seen.add(uid)

    exp = None
    trials = {}
    if op == "benchmark_launch":
        exp = store.get(params["id"], "benchmark_experiment")
        trials = _expected_trials(exp)
        if exp.get("remote_worker") != worker or response.get("id") != exp["id"]:
            raise ValueError("Unexpected benchmark experiment")
    returned_trials = set()
    for row in records:
        kind = row["kind"]
        check_id(row["id"])
        if kind not in OUTPUT_KINDS:
            raise ValueError("Unsupported remote record")
        if kind == "benchmark_experiment":
            if op == "benchmark_freeze":
                if (
                    row != response
                    or row.get("state") != "frozen"
                    or row.get("manifest_hash") != params["expected_manifest_hash"]
                    or row.get("selection")
                    != {
                        k: v for k, v in params.items() if k != "expected_manifest_hash"
                    }
                ):
                    raise ValueError(
                        "Frozen manifest does not match requested benchmark"
                    )
                saved.append({**row, **provenance, "submitted_by": job["actor"]})
            elif (
                not exp
                or row["id"] != exp["id"]
                or row["manifest_hash"] != exp["manifest_hash"]
            ):
                raise ValueError("Unexpected experiment update")
        elif kind == "benchmark_result":
            trial = trials.get(row["id"])
            if not trial or row["experiment_id"] != exp["id"]:
                raise ValueError("Unassigned trial")
            cell, repetition, seed = trial
            if (
                row["condition_id"] != cell["condition_id"]
                or row["adapter"] != cell["adapter"]
                or row["seed"] != seed
                or row["repetition"] != repetition
                or row["job_id"] != row["id"][:32]
            ):
                raise ValueError("Measured trial differs from the frozen condition")
            returned_trials.add(row["id"])
            saved.append({**row, **provenance})
        elif kind == "benchmark_score_pass":
            if row["trial_id"] not in trials or row["id"] != digest(
                {"trial": row["trial_id"], "primary": True}
            ):
                raise ValueError("Unexpected score pass")
            saved.append({**row, **provenance})
        elif kind == "factory_batch":
            if not training:
                raise ValueError("Unexpected production record")
            saved.append(row)
        # Never import another machine's runtime, engine, or local probe records.
    if op == "benchmark_freeze" and len(saved) != 1:
        raise ValueError("Missing frozen experiment")
    if exp and not report.get("error") and returned_trials != set(trials):
        raise ValueError("Missing measured trials")
    training_ids = set()
    seen.clear()
    for child in children:
        if training:
            retirement.reject(child["action"], child)
        check_id(child["id"])
        if child["status"] != "succeeded":
            if not report.get("error"):
                raise ValueError("Worker reported an unsuccessful child")
            continue
        if training and child["action"] == "factory_train":
            training_ids.add(child["id"])
            credits.append(("training", child["id"]))
        if (
            exp
            and child["action"] == "benchmark_trial"
            and child["trial_id"] in returned_trials
            and child["id"] == child["trial_id"][:32]
        ):
            credits.append(("benchmarking", child["trial_id"]))
    if len(training_ids) > len(report.get("assets", [])):
        raise ValueError("Missing trained adapter")
    if exp and not report.get("error") and len(credits) != len(trials):
        raise ValueError("Trial summaries missing")
    result = dict(
        response=response, children=children, assets=[], checkpoints=[], **provenance
    )

    def receive(pointer, parent):
        destination = store.root / parent / uuid.uuid4().hex
        worker_files.materialize(store, job, pointer, destination)
        pending.append(destination)
        return destination

    if report.get("artifacts"):
        raise ValueError("Transfer stage uploads are retired")
    registrations = []
    for item in report.get("assets", []):
        desc = item["descriptor"]
        if training:
            retirement.reject("factory_train", desc.get("metadata", {}))
        if training and desc["kind"] != "adapter":
            raise ValueError("Training can only return an adapter")
        if item["pointer"]["manifest"] != desc["manifest"]:
            raise ValueError("Asset manifest mismatch")
        path = receive(item["pointer"], "artifacts")
        registrations.append(worker_files.stage_asset(store, desc, path))
        result["assets"].append(desc)
    for item in report.get("checkpoints", []):
        if (
            item["child_id"] not in seen
            or item["pointer"]["manifest"]["digest"] != item["digest"]
        ):
            raise ValueError("Unassigned or changed checkpoint")
        destination = receive(item["pointer"], "remote/checkpoints")
        result["checkpoints"].append(
            {k: v for k, v in item.items() if k != "pointer"}
            | {"path": str(destination)}
        )

    def commit(db, user_id):
        from .approvals import register_db

        for register in registrations:
            register(db)
        for asset in result["assets"]:
            if asset["kind"] == "adapter":
                register_db(db, job, "adapter", asset["id"], user_id)
        for row in saved:
            if exp:
                old = db.execute(
                    "SELECT data FROM records WHERE id=?", (row["id"],)
                ).fetchone()
                if old and old[0] == encode(row):
                    continue
            db.execute(
                "INSERT INTO records VALUES (?,?,?,?)",
                (row["id"], row["kind"], row["created"], encode(row)),
            )
            if row["kind"] == "benchmark_result":
                register_db(db, job, "benchmark", row["id"], user_id)
        if exp:
            db.execute(
                "UPDATE records SET data=json_set(data,'$.state',?) WHERE id=? AND kind='benchmark_experiment'",
                ("failed" if report.get("error") else "complete", exp["id"]),
            )
        if user_id:
            for kind, uid in credits:
                users.remote_credit_db(db, user_id, kind, job["id"], uid, worker)

    return result, commit
