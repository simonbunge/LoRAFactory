"""Durable, reviewed local training and benchmark campaigns."""

from __future__ import annotations

import time

from . import retirement
from .benchmark import digest
from .catalog import Catalog, manifest
from .store import Conflict, commands_lock, encode, local, unpack

ACTIONS = {
    name: "admin"
    for name in (
        "campaign_preview",
        "campaign_submit",
        "campaign_list",
        "campaign_get",
        "campaign_cancel",
    )
}
_TERMINAL = {"completed", "blocked", "cancelled"}
_MAX_BUDGET = 10000


def _approval(store, kind, uid):
    from . import approvals

    return approvals.status(store, kind, uid)


def _available_asset(catalog, uid, kind, expected=None):
    asset = catalog.get_asset(uid)
    if asset["kind"] != kind:
        raise ValueError(f"{uid} is not a {kind}")
    if expected and asset["manifest_digest"] != expected:
        raise ValueError(f"Pinned {kind} revision changed")
    for replica in asset["replicas"]:
        if replica["status"] != "verified":
            continue
        try:
            if manifest(replica["path"])["digest"] == asset["manifest_digest"]:
                return asset
        except (OSError, ValueError):
            continue
    raise ValueError(f"Pinned {kind} has no verified available replica")


def _normalized(entry, default_preset):
    if not isinstance(entry, dict):
        raise ValueError("Each campaign entry must be an object")
    allowed = {
        "base_id",
        "specialist_id",
        "adapter_id",
        "preset",
        "workload_ids",
        "engine_id",
        "repetitions",
    }
    if set(entry) - allowed:
        raise ValueError("Campaign entry contains unsupported fields")
    base = entry.get("base_id")
    specialist, adapter = entry.get("specialist_id"), entry.get("adapter_id")
    if not isinstance(base, str) or not base:
        raise ValueError("Choose a base model for each entry")
    if bool(specialist) == bool(adapter) or any(
        x is not None and not isinstance(x, str) for x in (specialist, adapter)
    ):
        raise ValueError(
            "Choose exactly one specialist or existing adapter for each entry"
        )
    workloads = entry.get("workload_ids") or []
    if not isinstance(workloads, list) or any(
        not isinstance(x, str) or not x for x in workloads
    ):
        raise ValueError("Workload IDs must be a list")
    if len(set(workloads)) != len(workloads):
        raise ValueError("Choose each workload once per entry")
    if adapter and not workloads:
        raise ValueError("An existing-adapter entry requires workloads")
    repetitions = entry.get("repetitions", 1)
    if type(repetitions) is not int or not 1 <= repetitions <= _MAX_BUDGET:
        raise ValueError("Repetitions must be a positive integer")
    engine = entry.get("engine_id") or "transformers-local"
    if not isinstance(engine, str):
        raise ValueError("Choose an inference engine")
    preset = entry.get("preset", default_preset) or {}
    if not isinstance(preset, dict):
        raise ValueError("The training preset must be an object")
    return dict(
        base_id=base,
        specialist_id=specialist or None,
        adapter_id=adapter or None,
        preset=preset,
        workload_ids=workloads,
        engine_id=engine,
        repetitions=repetitions,
    )


def _benchmark_params(entry, adapter=None):
    result = {
        "bases": [entry["base_id"]],
        "engines": [entry["engine_id"]],
        "workloads": entry["workload_ids"],
        "repetitions": entry["repetitions"],
    }
    if adapter:
        result["adapters"] = [adapter]
    return result


def _train_params(entry):
    return {
        "target_ids": [entry["base_id"]],
        "specialist_id": entry["specialist_id"],
        "method": "direct_sft",
        "preset": entry["preset"],
    }


def _entry_preview(store, catalog, entry, index):
    reasons, pins = [], {}
    training = benchmark = None
    dependencies = []
    kind = (
        "training_and_benchmark"
        if entry["specialist_id"] and entry["workload_ids"]
        else "training"
        if entry["specialist_id"]
        else "benchmark"
    )
    try:
        base = _available_asset(catalog, entry["base_id"], "model")
        pins["base_digest"] = base["manifest_digest"]
    except (ValueError, KeyError, OSError) as exc:
        reasons.append(str(exc))
    if entry["specialist_id"]:
        try:
            specialist = store.get(entry["specialist_id"], "specialist")
            pins["specialist_digest"] = digest(specialist)
            plan = store.call("factory_preview", _train_params(entry))["plan"]
            training = {"plan": plan, "digest": plan["digest"]}
            valid = [row for row in plan.get("rows", []) if row.get("eligible")]
            if len(valid) != 1:
                reasons.extend(
                    reason
                    for row in plan.get("rows", [])
                    for reason in row.get("reasons", [])
                )
                if not reasons:
                    reasons.append("Training preview must resolve one eligible target")
        except (ValueError, KeyError, OSError, ImportError) as exc:
            reasons.append(str(exc))
        dependencies.append("training")
        if entry["workload_ids"]:
            dependencies.append("adapter approval")
    else:
        try:
            adapter = _available_asset(catalog, entry["adapter_id"], "adapter")
            pins["adapter_digest"] = adapter["manifest_digest"]
            pins["adapter_metadata_digest"] = digest(adapter["metadata"])
            target = (
                adapter["metadata"].get("target_base_id")
                or adapter["metadata"].get("target_base")
                or adapter["metadata"].get("base_id")
            )
            if target != entry["base_id"]:
                reasons.append("Adapter is bound to a different base")
            if adapter["metadata"].get("target_base_digest") not in (
                None,
                pins.get("base_digest"),
            ):
                reasons.append("Adapter is bound to a different base revision")
            if _approval(store, "adapter", adapter["id"]) not in (
                "approved",
                "released",
            ):
                reasons.append("Adapter requires administrator approval")
        except (ValueError, KeyError, OSError) as exc:
            reasons.append(str(exc))
    if entry["workload_ids"]:
        dependencies.extend(
            ["activation probe", "benchmark trials", "benchmark approval"]
        )
        workloads = []
        for uid in entry["workload_ids"]:
            try:
                workload = store.get(uid, "benchmark_workload")
                workloads.append({"id": uid, "digest": digest(workload)})
            except (ValueError, KeyError) as exc:
                reasons.append(str(exc))
        pins["workloads"] = workloads
        if entry["specialist_id"] and entry["engine_id"].startswith("server:"):
            reasons.append(
                "Managed servers are bound to a fixed adapter. Choose an in-process engine for a newly trained adapter."
            )
        try:
            control = store.call("benchmark_preview", _benchmark_params(entry))
            for cell in control.get("cells", []):
                if not cell.get("eligible"):
                    reasons.append(cell.get("reason") or "Base control is unavailable")
            if not control.get("cells"):
                reasons.append("No eligible benchmark control")
            engines = control.get("resolved", {}).get("engines", [])
            if engines and engines[0].get("binding"):
                pins["engine_binding"] = engines[0]["binding"]
                if (
                    entry["adapter_id"]
                    and engines[0]["binding"].get("adapter_id") != entry["adapter_id"]
                ):
                    reasons.append("Managed server is bound to a different adapter")
            benchmark = dict(
                engine_id=entry["engine_id"],
                workload_ids=entry["workload_ids"],
                repetitions=entry["repetitions"],
                trials=2 * len(entry["workload_ids"]) * entry["repetitions"],
                control_manifest_hash=control.get("manifest_hash"),
            )
        except (ValueError, KeyError, OSError, ImportError) as exc:
            reasons.append(str(exc))
    jobs = (1 if entry["specialist_id"] else 0) + (
        1 + benchmark["trials"] if benchmark else 0
    )
    return dict(
        index=index,
        input=entry,
        kind=kind,
        pins=pins,
        training=training,
        benchmark=benchmark,
        dependencies=dependencies,
        estimated_jobs=jobs,
        eligible=not reasons,
        reasons=list(dict.fromkeys(reasons)),
    )


def preview(store, p):
    retirement.reject("campaign_preview", p)
    name = p.get("name", "").strip()
    entries = p.get("entries")
    budget = p.get("job_budget")
    if not name or len(name) > 200:
        raise ValueError("Choose a campaign name of 1 to 200 characters")
    if not isinstance(entries, list) or not entries or len(entries) > _MAX_BUDGET:
        raise ValueError("Choose at least one campaign entry")
    if type(budget) is not int or not 1 <= budget <= _MAX_BUDGET:
        raise ValueError("Choose a positive job budget of at most 10000")
    preset = p.get("preset") or {}
    if not isinstance(preset, dict):
        raise ValueError("The campaign preset must be an object")
    normalized = [_normalized(entry, preset) for entry in entries]
    identities = [encode(entry) for entry in normalized]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate campaign entry")
    catalog = Catalog(store)
    rows = [
        _entry_preview(store, catalog, entry, index)
        for index, entry in enumerate(normalized)
    ]
    total = sum(row["estimated_jobs"] for row in rows if row["eligible"])
    errors = []
    if not total:
        errors.append("No eligible campaign entries")
    if total > budget:
        errors.append(f"Estimated {total} jobs exceeds the budget of {budget}")
    plan = dict(
        name=name,
        entries=rows,
        preset=preset,
        job_budget=budget,
        total_jobs=total,
        eligible=not errors,
        reasons=errors,
    )
    return {"plan": plan, "digest": digest(plan)}


def _write(store, campaign):
    return store.put("campaign", {**campaign, "updated": time.time()}, campaign["id"])


def _actor(campaign, entry, stage):
    return f"campaign:{campaign['id']}:{entry['index']}:{stage}"


def _command(store, campaign, entry, stage, action, params):
    actor = _actor(campaign, entry, stage)
    return store.command(action, params, actor=actor, scopes=("*",), key=actor)


def _find_job(store, campaign, entry, stage, action):
    with store.db() as db:
        matches = db.execute(
            "SELECT * FROM jobs WHERE actor=? AND action=? LIMIT 2",
            (_actor(campaign, entry, stage), action),
        ).fetchall()
    if len(matches) > 1:
        raise ValueError("Campaign found duplicate jobs for this stage")
    return unpack(matches[0]) if matches else None


def _check_pins(store, entry, adapter=None):
    spec, pins = entry["input"], entry["pins"]
    catalog = Catalog(store)
    _available_asset(catalog, spec["base_id"], "model", pins["base_digest"])
    if (
        spec["specialist_id"]
        and digest(store.get(spec["specialist_id"], "specialist"))
        != pins["specialist_digest"]
    ):
        raise ValueError("Specialist changed after campaign review")
    for item in pins.get("workloads", []):
        if digest(store.get(item["id"], "benchmark_workload")) != item["digest"]:
            raise ValueError("Workload changed after campaign review")
    if spec["adapter_id"]:
        existing = _available_asset(
            catalog, spec["adapter_id"], "adapter", pins["adapter_digest"]
        )
        if digest(existing["metadata"]) != pins["adapter_metadata_digest"]:
            raise ValueError("Existing adapter metadata changed after campaign review")
        if _approval(store, "adapter", spec["adapter_id"]) not in (
            "approved",
            "released",
        ):
            raise ValueError("Existing adapter is no longer approved")
    if adapter and spec["specialist_id"]:
        if _approval(store, "adapter", adapter) != "approved":
            raise ValueError("Produced adapter is not approved")
        produced = _available_asset(
            catalog, adapter, "adapter", entry["produced_adapter_digest"]
        )
        target = produced["metadata"].get("target_base_id") or produced["metadata"].get(
            "target_base"
        )
        if target != spec["base_id"] or produced["metadata"].get(
            "target_base_digest"
        ) not in (None, pins["base_digest"]):
            raise ValueError("Produced adapter is bound to a different base")
    if pins.get("engine_binding"):
        from .engines import server_binding

        if (
            server_binding(store, spec["engine_id"].removeprefix("server:"))
            != pins["engine_binding"]
        ):
            raise ValueError("Managed engine instance changed after campaign review")
    if spec["workload_ids"]:
        current = store.call("benchmark_preview", _benchmark_params(spec))
        if current.get("manifest_hash") != entry["benchmark"]["control_manifest_hash"]:
            raise ValueError(
                "Benchmark control or runtime changed after campaign review"
            )


def _advance(store, campaign, entry):
    spec, phase = entry["input"], entry["phase"]
    if entry["status"] in _TERMINAL:
        return
    # Retained campaign inputs must never be reinterpreted as a new SFT plan.
    retirement.reject("factory_preview", spec)
    retirement.reject("factory_train", entry.get("training") or {})
    if phase == "training":
        _check_pins(store, entry)
        job = _find_job(store, campaign, entry, "training", "factory_train")
        if (
            job
            and (job.get("payload", {}).get("plan") or {}).get("digest")
            != entry["training"]["digest"]
        ):
            raise ValueError("Recovered training job does not match the reviewed plan")
        if not job:
            params = {
                **_train_params(spec),
                "expected_digest": entry["training"]["digest"],
            }
            launched = _command(
                store, campaign, entry, "training", "factory_launch", params
            )
            if len(launched.get("jobs", [])) != 1:
                raise ValueError("Training did not submit exactly one job")
            job = launched["jobs"][0]
        entry.update(
            training_job_id=job["id"], phase="training_result", status="running"
        )
        return
    if phase == "training_result":
        job = store.job(entry["training_job_id"])
        if job["status"] in ("failed", "cancelled"):
            raise ValueError(job.get("error") or "Training failed")
        if job["status"] != "succeeded":
            return
        asset = (job.get("result") or {}).get("asset") or {}
        adapter, adapter_digest = asset.get("id"), asset.get("manifest_digest")
        if (
            not adapter
            or not isinstance(adapter_digest, str)
            or len(adapter_digest) != 64
        ):
            raise ValueError("Training returned no pinned adapter identity and digest")
        entry["produced_adapter_id"] = adapter
        entry["produced_adapter_digest"] = adapter_digest
        entry["phase"], entry["status"] = "adapter_approval", "waiting"
        return
    if phase == "adapter_approval":
        decision = _approval(store, "adapter", entry["produced_adapter_id"])
        if decision == "rejected":
            raise ValueError("Produced adapter was rejected")
        if decision != "approved":
            return
        if not spec["workload_ids"]:
            entry.update(phase="done", status="completed")
        else:
            entry.update(phase="probe", status="queued")
        return
    adapter = entry.get("produced_adapter_id") or spec["adapter_id"]
    if phase == "probe":
        _check_pins(store, entry, adapter)
        job = _find_job(store, campaign, entry, "probe", "benchmark_probe")
        if job:
            payload = job.get("payload") or {}
            if (
                payload.get("base_id"),
                payload.get("adapter_id"),
                payload.get("engine_id"),
            ) != (spec["base_id"], adapter, spec["engine_id"]):
                raise ValueError("Recovered probe does not match the reviewed inputs")
        if not job:
            job = _command(
                store,
                campaign,
                entry,
                "probe",
                "benchmark_probe",
                {
                    "base_id": spec["base_id"],
                    "adapter_id": adapter,
                    "engine_id": spec["engine_id"],
                },
            )
        entry.update(probe_job_id=job["id"], phase="probe_result", status="running")
        return
    if phase == "probe_result":
        job = store.job(entry["probe_job_id"])
        if job["status"] in ("failed", "cancelled"):
            raise ValueError(job.get("error") or "Adapter activation probe failed")
        if job["status"] != "succeeded":
            return
        if not (job.get("result") or {}).get("passed"):
            raise ValueError("Adapter activation was not confirmed")
        entry.update(phase="freeze", status="queued")
        return
    if phase == "freeze":
        _check_pins(store, entry, adapter)
        params = _benchmark_params(spec, adapter)
        params["campaign_marker"] = f"{campaign['id']}:{entry['index']}"
        existing = [
            r
            for r in store.list("benchmark_experiment")
            if r.get("selection", {}).get("campaign_marker")
            == params["campaign_marker"]
        ]
        if len(existing) > 1:
            raise ValueError("Campaign found duplicate frozen experiments")
        if existing:
            experiment = existing[0]
        else:
            plan = store.call("benchmark_preview", params)
            if (
                plan["counts"]["trials"] != entry["benchmark"]["trials"]
                or plan["counts"]["excluded_cells"]
            ):
                raise ValueError(
                    "Benchmark no longer matches the reviewed trial count or eligibility"
                )
            experiment = _command(
                store,
                campaign,
                entry,
                "freeze",
                "benchmark_freeze",
                {**params, "expected_manifest_hash": plan["manifest_hash"]},
            )
        entry.update(experiment_id=experiment["id"], phase="benchmark", status="queued")
        return
    if phase == "benchmark":
        _check_pins(store, entry, adapter)
        experiment = store.get(entry["experiment_id"], "benchmark_experiment")
        if experiment["plan"]["counts"]["trials"] != entry["benchmark"]["trials"]:
            raise ValueError("Frozen benchmark trial count changed")
        existing = [
            j
            for j in store.jobs()
            if j["action"] == "benchmark_trial"
            and (j.get("payload") or {}).get("experiment_id") == experiment["id"]
        ]
        if existing:
            jobs = [j["id"] for j in existing]
        else:
            jobs = _command(
                store,
                campaign,
                entry,
                "benchmark",
                "benchmark_launch",
                {"id": experiment["id"], "job_budget": entry["benchmark"]["trials"]},
            )["jobs"]
        if len(jobs) != entry["benchmark"]["trials"]:
            raise ValueError("Benchmark submitted an unexpected number of trials")
        entry.update(trial_job_ids=jobs, phase="benchmark_result", status="running")
        return
    if phase == "benchmark_result":
        jobs = [store.job(uid) for uid in entry["trial_job_ids"]]
        if any(j["status"] in ("failed", "cancelled") for j in jobs):
            raise ValueError("One or more benchmark trials failed")
        if any(j["status"] != "succeeded" for j in jobs):
            return
        ids = [(j.get("result") or {}).get("trial_id") for j in jobs]
        if any(not uid for uid in ids):
            raise ValueError("A completed benchmark did not report a trial identity")
        entry.update(trial_ids=ids, phase="benchmark_approval", status="waiting")
        return
    if phase == "benchmark_approval":
        decisions = [_approval(store, "benchmark", uid) for uid in entry["trial_ids"]]
        if "rejected" in decisions:
            raise ValueError("One or more benchmark trials were rejected")
        if all(decision == "approved" for decision in decisions):
            entry.update(phase="done", status="completed")
        return
    raise ValueError("Unknown campaign phase")


def tick(store):
    """Advance each independent branch once without waiting for a child job."""
    with commands_lock:
        for campaign in store.list("campaign"):
            if campaign["status"] != "running":
                continue
            submitter = campaign.get("submitted_by")
            if isinstance(submitter, str) and submitter.startswith(("admin:", "user:")):
                from .accounts import profile

                try:
                    if profile(store, submitter)["role"] != "admin":
                        raise PermissionError("Administrator access is required")
                except PermissionError:
                    for row in campaign["entries"]:
                        if row["status"] not in _TERMINAL:
                            row.update(
                                status="blocked",
                                phase="blocked",
                                error="Campaign submitter is disabled or no longer an administrator",
                            )
                    campaign["status"] = "completed_with_failures"
                    _write(store, campaign)
                    continue
            # Stage jobs and request keys are durable independently. Reconcile
            # them after interruption and checkpoint the campaign once per
            # tick, without rewriting a waiting campaign every two seconds.
            changed = False
            for row in campaign["entries"]:
                if row["status"] in _TERMINAL:
                    continue
                previous_phase = row["phase"]
                try:
                    _advance(store, campaign, row)
                except (ValueError, KeyError, OSError, ImportError, Conflict) as exc:
                    row.update(status="blocked", phase="blocked", error=str(exc))
                changed |= previous_phase != row["phase"]
            if all(row["status"] in _TERMINAL for row in campaign["entries"]):
                campaign["status"] = (
                    "completed"
                    if all(row["status"] == "completed" for row in campaign["entries"])
                    else "completed_with_failures"
                )
                changed = True
            if changed:
                _write(store, campaign)


def handle(store, action, p):
    if action == "campaign_preview":
        return preview(store, p)
    if action == "campaign_list":
        return {"campaigns": store.list("campaign")}
    if action == "campaign_get":
        return store.get(p["id"], "campaign")
    if action == "campaign_submit":
        with commands_lock:
            request_digest = digest({k: v for k, v in p.items() if k != "digest"})
            previous = next(
                (
                    r
                    for r in store.list("campaign")
                    if r.get("review_digest") == p.get("digest")
                ),
                None,
            )
            if previous and previous.get("request_digest"):
                if previous["request_digest"] != request_digest:
                    raise Conflict("Campaign request changed since review")
                return previous
            review = preview(store, p)
            if review["digest"] != p.get("digest"):
                raise Conflict("Campaign changed since review")
            if not review["plan"]["eligible"]:
                raise ValueError("; ".join(review["plan"]["reasons"]))
            if previous:
                return previous
            plan = review["plan"]
            rows = []
            for row in plan["entries"]:
                phase = "training" if row["input"]["specialist_id"] else "probe"
                rows.append(
                    {
                        **row,
                        "phase": phase if row["eligible"] else "blocked",
                        "status": "queued" if row["eligible"] else "blocked",
                        "error": None if row["eligible"] else "; ".join(row["reasons"]),
                    }
                )
            return store.put(
                "campaign",
                dict(
                    name=plan["name"],
                    status="running",
                    entries=rows,
                    job_budget=plan["job_budget"],
                    total_jobs=plan["total_jobs"],
                    review_digest=review["digest"],
                    request_digest=request_digest,
                    submitted_by=getattr(local, "actor", "owner"),
                    updated=time.time(),
                ),
            )
    if action == "campaign_cancel":
        with commands_lock:
            campaign = store.get(p["id"], "campaign")
            if campaign["status"] != "running":
                raise Conflict("Campaign is not running")
            for entry in campaign["entries"]:
                if entry["status"] in _TERMINAL:
                    continue
                ids = [
                    entry.get("training_job_id"),
                    entry.get("probe_job_id"),
                    *entry.get("trial_job_ids", []),
                ]
                # A process can stop after enqueueing a stage and before
                # recording its job ID in the campaign. Its stage actor is
                # stable, so cancellation can still find and stop that work.
                stage_actors = tuple(
                    _actor(campaign, entry, stage)
                    for stage in ("training", "probe", "benchmark")
                )
                with store.db() as db:
                    ids.extend(
                        job["id"]
                        for job in db.execute(
                            "SELECT id FROM jobs WHERE actor IN (?,?,?)", stage_actors
                        )
                    )
                for uid in set(filter(None, ids)):
                    job = store.job(uid)
                    if job["status"] in ("queued", "blocked", "paused", "running"):
                        _command(
                            store,
                            campaign,
                            entry,
                            "cancel:" + uid,
                            "control",
                            {"id": uid, "action": "cancel"},
                        )
                entry.update(status="cancelled", phase="cancelled")
            campaign["status"] = "cancelled"
            return _write(store, campaign)
    raise ValueError("Unknown campaign operation")
