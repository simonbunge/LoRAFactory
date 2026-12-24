"""Token-bound pull workers. Assignments and transfers are bound to renewable attempts."""

import argparse
import hashlib
import hmac
import json
import logging
import os
import shutil
import signal
import sqlite3
import ssl
import threading
import time

import httpx

from . import device_auth, distributed, hardware, users, worker_files, worker_operations
from .benchmark import score_results
from .runner import claim, finish
from .store import Conflict, Store, encode, redact
from .system import machine, workers

ACTIONS = {"worker_score_preview": "admin", "worker_score": "admin"}


def handle(store, action, p):
    trial = store.get(p["trial_id"], "benchmark_result")
    workload = store.get(trial["workload_id"], "benchmark_workload")
    dest = next(
        (
            w
            for w in workers(store)
            if w["id"] == p["worker_id"]
            and w["id"] != "local"
            and w["status"] == "online"
        ),
        None,
    )
    if not dest:
        raise ValueError("Choose an online remote worker")
    payload = {
        "worker_id": dest["id"],
        "snapshot_id": dest["snapshot_id"],
        "trial_id": trial["id"],
        "inputs": {
            "results": trial["results"],
            "cases": workload["cases"],
            "rule": p.get("rule", {"kind": "exact"}),
        },
    }
    digest = hashlib.sha256(encode(payload).encode()).hexdigest()
    if action == "worker_score_preview":
        return {"outbound": payload, "digest": digest}
    if digest != p.get("digest"):
        raise ValueError("Review worker, cases, references and outputs again")
    return store.enqueue(action, payload)


def _heartbeat(store, identity, p):
    allowed = set(machine_fields) | {"capabilities"}
    meta = {k: v for k, v in p.items() if k in allowed}
    if not isinstance(meta.get("capacity"), dict) or not isinstance(
        meta.get("accelerators", []), list
    ):
        raise ValueError("Invalid machine report")
    stable = hardware.stable(meta)
    stable["id"] = identity
    user_id = users.owner_id(store, identity)
    if user_id:
        with store.db() as db:
            stable["enrollment"] = db.execute(
                "SELECT created FROM worker_credentials WHERE identity=?", (identity,)
            ).fetchone()[0]
        meta.update(user_id=user_id, user_name=store.get(user_id, "user")["name"])
    snapshot = hashlib.sha256(encode(stable).encode()).hexdigest()
    meta["snapshot_id"] = snapshot
    with store.db(True) as db:
        now = time.time()
        if p.get("job_id"):
            if not db.execute(
                """UPDATE jobs SET lease=?,updated=?,progress=?,message=?
                 WHERE id=? AND worker=? AND attempt=? AND status='running' AND lease>?""",
                (
                    now + 60,
                    now,
                    min(0.999, max(0, float(p.get("progress", 0)))),
                    redact(str(p.get("message", "Running"))[:500]),
                    p["job_id"],
                    identity,
                    p["attempt"],
                    now,
                ),
            ).rowcount:
                raise Conflict("Attempt expired")
            for line in p.get("events", [])[:500]:
                store.event(db, p["job_id"], str(line)[:4096])
        row = dict(
            stable,
            id=snapshot,
            worker_id=identity,
            kind="machine_snapshot",
            created=now,
        )
        db.execute(
            "INSERT OR IGNORE INTO records VALUES(?,?,?,?)",
            (snapshot, "machine_snapshot", now, encode(row)),
        )
        db.execute(
            "INSERT OR REPLACE INTO workers VALUES(?,?,?)",
            (identity, encode(meta), now),
        )
        if isinstance(p.get("inventory"), dict):
            db.execute(
                "INSERT OR REPLACE INTO worker_inventory VALUES(?,?)",
                (identity, encode(p["inventory"])),
            )
    return {"snapshot_id": snapshot}


machine_fields = "name platform arch python capacity isolation memory cpu os accelerators runtimes installations telemetry reservations".split()


def attach(app, store):
    from fastapi import HTTPException, Request

    users.initialize(store)
    device_auth.attach(app, store)
    with store.db(True) as db:
        db.execute(
            "CREATE TABLE IF NOT EXISTS worker_inventory(identity TEXT PRIMARY KEY,data TEXT)"
        )
    tokens = json.loads(os.getenv("LORAFACTORY_WORKERS", "{}"))

    def authenticate(identity, request):
        header = request.headers.get("authorization", "")
        if not header.startswith("Bearer ") or identity in ("local", "auto"):
            raise HTTPException(403, "Worker identity required")
        token = header[7:]
        known = tokens.get(identity)
        if device_auth.managed(store, identity):
            valid = device_auth.authorized(store, identity, token)
        else:
            valid = bool(known and hmac.compare_digest(token.encode(), known.encode()))
        if not valid:
            raise HTTPException(403, "Worker identity required")

    worker_files.attach(app, store, authenticate)

    @app.post("/worker/{identity}/{action}")
    def protocol(identity: str, action: str, request: Request, p: dict):
        authenticate(identity, request)
        if action == "heartbeat":
            try:
                return _heartbeat(store, identity, p)
            except Conflict as exc:
                raise HTTPException(409, str(exc)) from exc
            except (TypeError, ValueError, KeyError, AttributeError) as exc:
                raise HTTPException(422, "Invalid machine report") from exc
        remote = next(
            (
                w
                for w in workers(store)
                if w["id"] == identity and w["status"] == "online"
            ),
            None,
        )
        if not remote:
            raise HTTPException(409, "Heartbeat required")
        if action == "claim":
            job = claim(
                store,
                identity,
                remote["capacity"],
                {"worker_probe", "worker_score", "remote_execute"},
            )
            if job:
                try:
                    if (
                        job["payload"].get("snapshot_id", remote["snapshot_id"])
                        != remote["snapshot_id"]
                    ):
                        raise ValueError(
                            "Worker snapshot changed. Create another preview."
                        )
                    if job["action"] == "remote_execute":
                        distributed.prepare_claim(store, remote, job)
                except (ValueError, KeyError, Conflict, PermissionError) as exc:
                    finish(store, job, "failed", error=str(exc))
                    return {"job": None}
            return {"job": job}
        if action != "finish":
            raise HTTPException(404, "Unknown worker operation")
        try:
            job = store.job(p["id"])
        except (KeyError, ValueError) as exc:
            raise HTTPException(409, "Attempt not assigned") from exc
        if (
            job["worker"] != identity
            or job["status"] != "running"
            or job["attempt"] != p.get("attempt")
            or job["lease"] <= time.time()
        ):
            raise HTTPException(409, "Attempt expired or not assigned")
        error = p.get("error")
        result = p.get("result") if not error else None
        commit = None
        pending = []
        done = False
        try:
            if not error and job["action"] == "worker_score":
                if score_results(**job["payload"]["inputs"]) != result:
                    raise ValueError("Worker scoring contract mismatch")
            if not error and job["action"] == "remote_execute":
                result, commit = distributed.accept(store, job, result, pending)
                error = p["result"].get("error")
            authenticate(identity, request)
            done = finish(
                store,
                job,
                "failed" if error else "succeeded",
                result,
                error,
                commit=commit,
            )
        except (
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            Conflict,
            OSError,
            sqlite3.IntegrityError,
        ) as exc:
            commit = None
            done = finish(
                store, job, "failed", error="Worker result rejected. " + str(exc)
            )
        finally:
            if not done or commit is None:
                for path in pending:
                    shutil.rmtree(path, ignore_errors=True)
        if not done:
            raise HTTPException(409, "Stale result")
        if job["action"] == "remote_execute":
            worker_files.discard_attempt(store, job["id"], job["attempt"])
        return {"accepted": True}


def _snapshot(root, identity):
    meta = machine(root)
    meta.update(id=identity, capabilities=sorted(worker_operations.OPERATIONS))
    engines = root.call("engine_list", {})
    logs = {}
    for server in engines["servers"]:
        try:
            logs[server["id"]] = root.call("engine_logs", {"id": server["id"]})
        except (OSError, ValueError):
            continue
    meta["inventory"] = dict(
        engines=engines,
        logs=logs,
        recipes=root.call("runtime_recipes", {}),
        installations=root.list("installation"),
    )
    return meta


def poll(client, identity, root, shutdown=None):
    """Lease exactly one job. Keep renewing during file transfer and compute."""

    def send(action, p):
        response = client.post(f"/worker/{identity}/{action}", json=p)
        response.raise_for_status()
        return response.json()

    snapshot = _snapshot(root, identity)
    current = send("heartbeat", snapshot)
    job = send("claim", {})["job"]
    if not job:
        return False
    message = dict(id=job["id"], attempt=job["attempt"])
    stopped, cancel = threading.Event(), threading.Event()
    with root.db() as db:
        cursor = db.execute("SELECT coalesce(max(id),0) FROM events").fetchone()[0]

    renewal = threading.Lock()

    def renew():
        with renewal:
            send_progress()

    def send_progress():
        nonlocal cursor
        events = root.events(cursor)
        progress = 0
        status = "Executing " + job["payload"].get("operation", job["action"])
        with root.db() as db:
            active = db.execute(
                "SELECT action,progress,message FROM jobs WHERE status='running' ORDER BY updated DESC LIMIT 1"
            ).fetchone()
        if active:
            progress = active["progress"]
            status = active["action"] + " · " + active["message"]
        info = _snapshot(root, identity)
        req = job["payload"].get("requirements", {})
        info["reservations"].append(
            {"job_id": job["id"], "action": job["action"], "resources": req}
        )
        send(
            "heartbeat",
            dict(
                info,
                job_id=job["id"],
                attempt=job["attempt"],
                events=[r["message"] for r in events],
                progress=progress,
                message=status,
            ),
        )
        if events:
            cursor = events[-1]["id"]

    def keep_alive():
        last = time.monotonic()
        while not stopped.wait(2):
            if shutdown and shutdown.is_set():
                cancel.set()
                return
            try:
                renew()
                last = time.monotonic()
            except httpx.HTTPStatusError as exc:
                if (
                    exc.response.status_code in (401, 403, 409)
                    or time.monotonic() - last > 40
                ):
                    cancel.set()
                    return
            except (httpx.TransportError, ValueError, OSError, sqlite3.Error):
                if time.monotonic() - last > 40:
                    cancel.set()
                    return

    thread = threading.Thread(target=keep_alive, daemon=True)
    thread.start()
    try:
        try:
            if job["action"] == "worker_probe":
                message["result"] = {
                    k: v for k, v in snapshot.items() if k != "inventory"
                }
            elif job["action"] == "worker_score":
                message["result"] = score_results(**job["payload"]["inputs"])
            elif job["action"] == "remote_execute":
                if current["snapshot_id"] != job["payload"]["snapshot_id"]:
                    raise ValueError("Unexpected worker snapshot")
                reasons = hardware.eligible(snapshot, job["payload"]["requirements"])
                if reasons:
                    raise ValueError(", ".join(reasons))
                message["result"] = worker_operations.execute(
                    client, identity, job, root, cancel
                )
            else:
                raise ValueError("Unsupported remote operation")
        except Exception as exc:
            message["error"] = redact(str(exc) or type(exc).__name__)
        try:
            if not cancel.is_set():
                renew()
                send("finish", message)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code != 409:
                raise
    finally:
        stopped.set()
        thread.join(timeout=10)
    return True


def main():
    from . import engine_installs, engines
    from .ownership import owner
    from .runner import reconcile

    parser = argparse.ArgumentParser(
        description="Connect this execution worker to LoRAFactory"
    )
    parser.add_argument("identity")
    parser.add_argument("--url", default="http://127.0.0.1:8790")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument(
        "--once", action="store_true", help="Check in and accept at most one assignment"
    )
    parser.add_argument(
        "--enroll", action="store_true", help="Request a code for approval in Users"
    )
    parser.add_argument("--ca-file", help="PEM CA certificate for a private server")
    args = parser.parse_args()
    if not device_auth.IDENTITY.fullmatch(args.identity) or args.identity in (
        "local",
        "auto",
    ):
        parser.error("Invalid or reserved worker name")
    url = httpx.URL(args.url)
    if (
        url.userinfo
        or url.query
        or url.fragment
        or not url.host
        or url.path != "/"
        or (
            url.scheme != "https"
            and not (
                url.scheme == "http" and url.host in ("127.0.0.1", "localhost", "::1")
            )
        )
    ):
        parser.error("Use an HTTPS server origin or HTTP loopback tunnel")
    verify = ssl.create_default_context(cafile=args.ca_file) if args.ca_file else True
    root = Store(args.data_dir)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    with (
        owner(root),
        httpx.Client(
            base_url=args.url, trust_env=False, verify=verify, timeout=30
        ) as client,
    ):
        token = (
            None
            if args.enroll
            else (
                device_auth.load_token(root.root, args.identity, url)
                or os.environ.get("LORAFACTORY_WORKER_TOKEN")
            )
        )
        if not token:
            token = device_auth.enroll(client, args.identity, root.root)
        client.headers["Authorization"] = "Bearer " + token
        reconcile(root, True)
        engines.reconcile(root)
        engine_installs.reconcile(root)
        try:
            while not stop.is_set():
                try:
                    worked = poll(client, args.identity, root, stop)
                    if args.once:
                        return
                    stop.wait(0.1 if worked else 3)
                except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                    if (
                        args.once
                        or isinstance(exc, httpx.HTTPStatusError)
                        and exc.response.status_code in (401, 403)
                    ):
                        raise
                    logging.warning(
                        "Worker connection interrupted. Retrying. %s", redact(str(exc))
                    )
                    stop.wait(5)
        finally:
            engines.shutdown(root)


if __name__ == "__main__":
    main()
