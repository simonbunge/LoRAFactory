"""Matrix selection, stable runtime identity and batch state transitions."""

import itertools
import platform
import sys
import time
from importlib.metadata import PackageNotFoundError, version

from .store import encode, local

ACTIONS = {"experiment_control": "run"}


def snapshot():
    packages = {}
    for name in ("torch", "transformers", "peft", "safetensors", "tokenizers"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return dict(
        worker="local",
        arch=platform.machine(),
        platform=platform.platform(),
        python=sys.version,
        packages=packages,
        protocol="isolated-process-v1",
        scorer="exact-v1",
    )


def selections(spec, axes, items):
    mode = spec.get("combination", "cartesian")
    values = [items[a] for a in axes]
    if mode == "paired":
        lengths = {len(v) for v in values if len(v) > 1}
        if len(lengths) > 1:
            raise ValueError("Paired axes require equal lengths or a fixed singleton")
        rows = zip(*(v if len(v) > 1 else v * next(iter(lengths), 1) for v in values))
    elif mode == "cartesian":
        rows = itertools.product(*values)
    else:
        raise ValueError("Expected paired or cartesian combination")
    include = spec.get("include", [])
    exclude = spec.get("exclude", [])
    for rule in include + exclude:
        if not rule or not isinstance(rule, dict) or set(rule) - set(axes):
            raise ValueError("Use a nonempty selection of matrix axes")
    for combo in rows:
        ids = {axis: item["id"] for axis, item in zip(axes, combo)}

        def matches(rule):
            return all(ids[k] == v for k, v in rule.items())

        if (not include or any(map(matches, include))) and not any(
            map(matches, exclude)
        ):
            yield combo


def expand_specialists(store, p):
    if not p.get("specialists"):
        return p
    from .catalog import Catalog

    assets = Catalog(store).list_assets()
    resolved = list(p.get("adapters", []))
    for selector in p["specialists"]:
        for base in p["bases"]:
            uid = base if isinstance(base, str) else base["id"]
            choices = [
                a
                for a in assets
                if a["kind"] == "adapter"
                and a["metadata"].get("specialist_id") == selector["id"]
                and a["metadata"].get("target_base_id") == uid
                and (
                    not selector.get("method")
                    or a["metadata"].get("production_method") == selector["method"]
                )
            ]
            if len(choices) != 1:
                raise ValueError(
                    f"Specialist {selector['id']} has {len(choices)} matches for {uid}. Select an explicit adapter version."
                )
            resolved.append({"id": choices[0]["id"]})
    return {**p, "adapters": resolved}


def launch(store, exp, budget):
    from .benchmark import digest
    from .catalog import Catalog

    if exp.get("remote_worker"):
        raise ValueError("Select the worker used to freeze this experiment")
    plan = exp["plan"]
    if exp["state"] not in ("frozen", "running"):
        raise ValueError("Select a frozen experiment or use retry")
    if not isinstance(budget, int) or not 1 <= plan["counts"]["trials"] <= budget:
        raise ValueError("No trials or planned trials exceed budget")
    if exp["spec"]["runtime"] != snapshot():
        raise ValueError("Runtime changed. Review a new preview.")
    catalog = Catalog(store)
    eligible = [cell for cell in plan["cells"] if cell["eligible"]]
    used = {cell[k] for cell in eligible for k in ("base", "adapter")}
    for asset in exp["spec"]["bases"] + exp["spec"]["adapters"]:
        if asset["id"] in used:
            catalog.resolve_verified(asset["id"], asset["digest"])
    engines = {
        condition["id"]: condition["engines"] for condition in plan["conditions"]
    }
    for failure in store.list("benchmark_isolation_failure"):
        if any(
            c["adapter"] == failure["adapter_id"]
            and c["base"] == failure["base_id"]
            and failure.get("engine_id") in (None, engines[c["condition_id"]])
            for c in eligible
        ):
            raise ValueError("Isolation evidence changed. Review another preview.")
    ids = []
    with store.db(True) as db:
        for cell in eligible:
            for repetition, seed in enumerate(plan["seeds"]):
                key = digest(
                    {
                        "experiment": exp["id"],
                        "cell": cell["id"],
                        "repetition": repetition,
                    }
                )
                payload = dict(
                    experiment_id=exp["id"],
                    cell=cell,
                    engine_id=engines[cell["condition_id"]],
                    repetition=repetition,
                    seed=seed,
                    trial_id=key,
                )
                uid = key[:32]
                ids.append(uid)
                now = time.time()
                if db.execute(
                    """INSERT OR IGNORE INTO jobs(id,action,payload,status,created,updated,dependencies,actor,worker) VALUES(?,'benchmark_trial',?,'queued',?,?,'[]',?,'local')""",
                    (uid, encode(payload), now, now, getattr(local, "actor", "owner")),
                ).rowcount:
                    store.attribute(db, uid, "local")
                    store.event(db, uid, "Queued trial")
        db.execute(
            "UPDATE records SET data=json_set(data,'$.state','running') WHERE id=?",
            (exp["id"],),
        )
    return {"id": exp["id"], "jobs": ids, "count": len(ids)}


def update_batch(db, job):
    if job["action"] != "benchmark_trial":
        return
    uid = job["payload"]["experiment_id"]
    if not db.execute(
        """SELECT 1 FROM jobs WHERE action='benchmark_trial' AND json_extract(payload,'$.experiment_id')=? AND status IN ('queued','blocked','running','paused')""",
        (uid,),
    ).fetchone():
        db.execute(
            "UPDATE records SET data=json_set(data,'$.state','complete') WHERE id=? AND json_extract(data,'$.state')='running'",
            (uid,),
        )


def handle(store, action, p):
    exp = store.get(p["id"], "benchmark_experiment")
    act = p["action"]
    if act == "clone":
        return {"selection": exp.get("selection", exp["spec"])}
    if act not in ("pause", "resume", "retry", "cancel"):
        raise ValueError("Unknown experiment operation")
    from .runner import stop_group

    allowed = {
        "pause": ["queued", "blocked"],
        "resume": ["paused"],
        "retry": ["failed", "cancelled"],
        "cancel": ["paused", "queued", "running", "blocked"],
    }[act]
    status = {"pause": "paused", "cancel": "cancelled"}.get(act, "queued")
    changes = 0
    with store.db(True) as db:
        for row in db.execute(
            "SELECT * FROM jobs WHERE action='benchmark_trial' AND json_extract(payload,'$.experiment_id')=?",
            (exp["id"],),
        ).fetchall():
            if row["status"] not in allowed:
                continue
            if row["status"] == "running":
                stop_group(row["pid"], row["id"])
                db.execute(
                    "UPDATE attempts SET status='cancelled',finished=? WHERE job_id=? AND attempt=?",
                    (time.time(), row["id"], row["attempt"]),
                )
            db.execute(
                "UPDATE jobs SET status=?,message=?,error=NULL,updated=?,lease=NULL,pid=NULL WHERE id=?",
                (status, status, time.time(), row["id"]),
            )
            store.event(db, row["id"], f"Experiment {act}")
            changes += 1
        if not changes:
            raise ValueError("No applicable trials")
        state = "running" if status == "queued" else status
        db.execute(
            "UPDATE records SET data=json_set(data,'$.state',?) WHERE id=?",
            (state, exp["id"]),
        )
    return {"id": exp["id"], "state": state, "changed": changes}
