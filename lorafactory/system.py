import json
import platform
import sys
import time
from importlib.metadata import version

import psutil

from . import hardware, retirement
from .runner import control
from .schemas import public_actions as actions

ACTIONS = {
    "state": "read",
    "trial_detail": "read",
    "events": "read",
    "control": "run",
    "job": "read",
    "jobs": "read",
    "records": "read",
    "workers": "read",
    "actions": "read",
    "audit": "admin",
    "worker_probe": "run",
    "storage": "read",
    "cleanup_preview": "admin",
    "cleanup": "admin",
}


def machine(store):
    ram = psutil.virtual_memory()
    return dict(
        id="local",
        name=platform.node() or "Local",
        platform=platform.platform(),
        arch=platform.machine(),
        python=sys.version.split()[0],
        status="online",
        isolation=["native trusted subprocess"],
        memory=ram.total,
        heartbeat=time.time(),
        **hardware.inventory(store),
    )


def _snapshot(data):
    snapshot = json.loads(data)
    if "capabilities" in snapshot:
        snapshot["capabilities"] = [
            op
            for op in snapshot["capabilities"]
            if op not in retirement.RETIRED_ACTIONS
        ]
    return snapshot


def workers(store):
    with store.db() as db:
        return [machine(store)] + [
            {
                **_snapshot(row["snapshot"]),
                "id": row["id"],
                "heartbeat": row["heartbeat"],
                "status": "online"
                if time.time() - row["heartbeat"] < 60
                else "offline",
            }
            for row in db.execute("SELECT * FROM workers")
        ]


def page(items, p):
    start = max(0, int(p.get("offset", 0)))
    end = start + min(500, max(1, int(p.get("limit", 100))))
    return {"items": items[start:end], "total": len(items)}


def handle(store, action, p):
    if action == "trial_detail":
        trial = store.get(p["id"], "benchmark_result")
        return {
            "trial": trial,
            "passes": [
                r
                for r in store.list("benchmark_score_pass")
                if r.get("trial_id") == trial["id"]
            ],
        }
    if action == "state":
        with store.db() as db:
            cursor = db.execute("SELECT coalesce(max(id),0) FROM events").fetchone()[0]
            records = [
                json.loads(row[0])
                for row in db.execute("""SELECT json_remove(data,'$.train','$.validation','$.demonstrations','$.discriminator','$.synthetic_inputs','$.forbidden_hashes')
                FROM records WHERE kind IN ('installation','specialist','benchmark_view','benchmark_experiment','benchmark_workload','profile','transfer_kit','training_mix','prepared_data','publication') ORDER BY created DESC""")
            ]
        return dict(
            cursor=cursor,
            data_dir=str(store.root),
            imports=str(store.imports),
            version=version("lorafactory"),
            records=records,
            workers=workers(store),
            jobs=store.jobs(),
            actions=actions(),
        )
    if action == "actions":
        return {"actions": actions()}
    if action == "jobs":
        return page(store.jobs(), p)
    if action == "records":
        return page(store.list(p.get("kind")), p)
    if action == "workers":
        return {"workers": workers(store)}
    if action == "events":
        return {"items": store.events(int(p.get("after", 0)), p.get("job_id"))}
    if action == "control":
        return control(store, p["id"], p["action"])
    if action == "job":
        with store.db() as db:
            return dict(
                job=store.job(p["id"]),
                attempts=[
                    dict(r)
                    for r in db.execute(
                        "SELECT * FROM attempts WHERE job_id=? ORDER BY attempt",
                        (p["id"],),
                    )
                ],
            )
    if action == "audit":
        with store.db() as db:
            return page(
                [dict(r) for r in db.execute("SELECT * FROM audit ORDER BY id DESC")], p
            )
    if action == "worker_probe":
        if p["worker_id"] not in {w["id"] for w in workers(store)}:
            raise ValueError("Unknown worker")
        return store.enqueue(action, {"worker_id": p["worker_id"]})
    if action == "storage":
        return {
            "bytes": {
                d.name: sum(
                    f.stat().st_size
                    for f in d.rglob("*")
                    if f.is_file() and not f.is_symlink()
                )
                for d in store.root.iterdir()
                if d.is_dir() and not d.is_symlink()
            }
        }
    if action in ("cleanup", "cleanup_preview"):
        before = float(p["before"])
        with store.db(True) as db:
            where = "created<? AND job_id IN (SELECT id FROM jobs WHERE status IN ('succeeded','cancelled','failed'))"
            count, last = db.execute(
                "SELECT count(*),max(id) FROM events WHERE " + where, (before,)
            ).fetchone()
            preview = dict(
                before=before,
                count=count,
                last=last,
                loss="Attempt logs and progress history only",
            )
            if action == "cleanup":
                if p.get("review") != preview:
                    raise ValueError("Refresh cleanup preview")
                db.execute("DELETE FROM events WHERE " + where, (before,))
            return preview
    raise ValueError("Unknown system operation")


def execute(store, action, p, job_id):
    if action == "worker_probe":
        return machine(store)
    raise ValueError("Unsupported system job")
