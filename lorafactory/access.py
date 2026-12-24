"""Shared role checks for browser, API, MCP and worker dispatch."""

from . import accounts, users
from .store import local

# Members may execute only through remote_execute. Explicitly list nested
# operations so no future installation, publication or administrative command
# can become available just by being added to the worker protocol.
MEMBER_OPERATIONS = frozenset(
    """
    factory_preview factory_launch trans_preview trans_launch trans_kit_preview trans_kit_prepare
    benchmark_preview benchmark_freeze benchmark_launch benchmark_probe benchmark_isolation_probe
    recover_training data_tokens
""".split()
)
MEMBER_ACTIONS = frozenset(
    """
    actions state catalog_list catalog_get workers jobs job events control
    remote_preview remote_execute remote_inventory approval_list approval_get
    workload_list workload_history workload_export benchmark_comparison
    benchmark_export benchmark_views trial_detail analysis_comparison
""".split()
)
LOCAL_EXECUTION = frozenset(
    """
    factory_launch trans_launch trans_kit_prepare conversion_launch recover_training
    benchmark_launch benchmark_probe benchmark_isolation_probe experiment_control
    benchmark_score benchmark_isolation_failure runtime_score
""".split()
)


def actor():
    return getattr(local, "actor", "owner")


def user_id():
    principal = actor()
    return principal.split(":", 1)[1] if principal.startswith("user:") else None


def private_jobs():
    return user_id() is not None or getattr(local, "restricted_mcp", False)


def owns(store, identity):
    return (
        identity not in ("local", "auto")
        and user_id() is not None
        and users.owner_id(store, identity) == user_id()
    )


def check_worker(store, identity):
    if user_id() and not owns(store, identity):
        raise PermissionError("Choose an active worker assigned to your account")


def authorize(store, action, p, principal, scopes):
    if principal.startswith(("admin:", "user:")):
        accounts.profile(store, principal)
    if principal == "mcp" and not set(scopes).intersection({"*", "admin"}):
        if action in ("job", "events") and (p.get("job_id") or p.get("id")):
            record = store.job(p.get("job_id") or p["id"])
            if record["actor"] != "mcp" or record["action"] in (
                "remote_execute",
                "benchmark_trial",
                "factory_train",
                "trans_run",
                "conversion_job",
            ):
                raise PermissionError(
                    "Private job evidence requires administrator access"
                )
        if (
            action in LOCAL_EXECUTION
            or action == "control"
            and store.job(p["id"])["action"] != "worker_probe"
        ):
            raise PermissionError("Main server execution requires administrator access")
    if not user_id():
        return
    if action not in MEMBER_ACTIONS:
        raise PermissionError(
            "Administrator access required. Use your registered worker for training and benchmarking."
        )
    if action in ("remote_preview", "remote_execute", "remote_inventory"):
        if action != "remote_inventory":
            if p["operation"] not in MEMBER_OPERATIONS:
                raise PermissionError("This worker operation requires an administrator")
            if p["operation"] == "benchmark_launch":
                exp = store.get(p["params"]["id"], "benchmark_experiment")
                if exp.get("submitted_by") != principal:
                    raise PermissionError("Select your own frozen experiment")
            if p["operation"] == "recover_training":
                if not any(
                    j["actor"] == principal
                    and any(
                        c["child_id"] == p["params"]["id"]
                        for c in (j.get("result") or {}).get("checkpoints", [])
                    )
                    for j in store.jobs()
                ):
                    raise PermissionError("Select your own checkpoint")
        if p["worker_id"] != "auto" or action == "remote_inventory":
            check_worker(store, p["worker_id"])
    if action in ("job", "control") or action == "events" and p.get("job_id"):
        job = store.job(p.get("job_id") or p["id"])
        if job["actor"] != principal or job["action"] != "remote_execute":
            raise PermissionError("Only your own worker jobs are available")
        if action == "control":
            check_worker(store, job["worker"])


def check_enqueue(db, action, payload):
    if not user_id():
        return
    if (
        action != "remote_execute"
        or payload.get("operation") not in MEMBER_OPERATIONS
        or payload.get("worker_id") in ("local", "auto", None)
        or users.owner_db(db, payload["worker_id"]) != user_id()
    ):
        raise PermissionError("Only an assigned worker may execute this job")


def local_claim_denial(db, actor):
    """Resolve the original account even when a campaign stage queued the job."""
    if actor.startswith("campaign:"):
        campaign = db.execute(
            """SELECT json_extract(data,'$.submitted_by') AS submitter,
                      json_extract(data,'$.status') AS status
               FROM records WHERE id=? AND kind='campaign'""",
            (actor.split(":")[1],),
        ).fetchone()
        if not campaign or campaign["status"] != "running" or not campaign["submitter"]:
            return "The campaign is no longer active"
        actor = campaign["submitter"]
    if actor.startswith(("user:", "admin:")):
        role, uid = actor.split(":", 1)
        if (
            role != "admin"
            or not db.execute(
                """SELECT 1 FROM records WHERE kind='user' AND id=?
               AND json_extract(data,'$.enabled')=1 AND json_extract(data,'$.role')='admin'""",
                (uid,),
            ).fetchone()
        ):
            return "The submitter no longer has main server execution access"
    return None


def filter_result(store, action, result):
    if getattr(local, "restricted_mcp", False) and action in ("state", "jobs"):
        field = "jobs" if action == "state" else "items"
        result[field] = [
            j
            for j in result[field]
            if j["action"]
            not in (
                "remote_execute",
                "benchmark_trial",
                "factory_train",
                "trans_run",
                "conversion_job",
            )
        ]
    if not user_id():
        return result
    if action in ("workers", "state"):
        result["workers"] = [w for w in result["workers"] if owns(store, w["id"])]
    if action in ("state", "actions"):
        result["actions"] = {
            k: v for k, v in result["actions"].items() if k in MEMBER_ACTIONS
        }
    if action == "state":
        result["data_dir"] = result["imports"] = ""
        result["records"] = [
            row
            for row in result["records"]
            if row["kind"]
            in {
                "training_mix",
                "prepared_data",
                "transfer_kit",
                "specialist",
                "benchmark_experiment",
                "benchmark_workload",
            }
        ]
        for row in result["records"]:
            if (
                row["kind"] == "benchmark_experiment"
                and row.get("submitted_by") != actor()
            ):
                row.pop("spec", None)
                row.pop("selection", None)
                row["plan"] = {"counts": row["plan"]["counts"]}
    if action in ("catalog_list", "catalog_get"):
        for asset in result.get("assets") or (
            [result["asset"]] if "asset" in result else []
        ):
            asset.pop("source", None)
            for replica in asset.get("replicas", []):
                replica.pop("path", None)
    return result
