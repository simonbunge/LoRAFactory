"""Token-bound pull workers. Only reviewed scoring inputs and hardware probes travel."""

import argparse
import hashlib
import hmac
import json
import os
import re
import time

import httpx
from fastapi import HTTPException, Request

from .benchmark import score_results
from .runner import claim, finish
from .store import Store, encode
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


def attach(app, store):
    tokens = json.loads(os.getenv("LORAFACTORY_WORKERS", "{}"))

    @app.post("/worker/{identity}/{action}")
    def protocol(identity: str, action: str, request: Request, p: dict):
        token = tokens.get(identity)
        if (
            not token
            or identity == "local"
            or not hmac.compare_digest(
                request.headers.get("authorization", "").encode(),
                ("Bearer " + token).encode(),
            )
        ):
            raise HTTPException(403, "Worker identity required")
        if action == "heartbeat":
            meta = {
                k: p[k]
                for k in [
                    "name",
                    "platform",
                    "arch",
                    "python",
                    "capacity",
                    "isolation",
                    "memory",
                ]
            }
            stable = {k: v for k, v in meta.items() if k != "capacity"}
            stable["id"] = identity
            snapshot = hashlib.sha256(encode(stable).encode()).hexdigest()
            meta["snapshot_id"] = snapshot
            store.put(
                "machine_snapshot",
                {
                    "worker_id": identity,
                    **{k: v for k, v in stable.items() if k != "id"},
                },
                snapshot,
            )
            with store.db(True) as db:
                db.execute(
                    "INSERT OR REPLACE INTO workers VALUES(?,?,?)",
                    (identity, encode(meta), time.time()),
                )
                if p.get("job_id"):
                    if not db.execute(
                        "UPDATE jobs SET lease=? WHERE id=? AND worker=? AND attempt=? AND status='running' AND lease>?",
                        (
                            time.time() + 60,
                            p["job_id"],
                            identity,
                            p["attempt"],
                            time.time(),
                        ),
                    ).rowcount:
                        raise HTTPException(409, "Attempt expired")
            return {"snapshot_id": snapshot}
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
                store, identity, remote["capacity"], {"worker_probe", "worker_score"}
            )
            if (
                job
                and job["payload"].get("snapshot_id", remote["snapshot_id"])
                != remote["snapshot_id"]
            ):
                finish(
                    store,
                    job,
                    "failed",
                    error="Worker snapshot changed. Create another preview.",
                )
                return {"job": None}
            return {"job": job}
        if action == "finish":
            job = store.job(p["id"])
            if (
                job["worker"] != identity
                or job["status"] != "running"
                or job["attempt"] != p["attempt"]
                or job["lease"] <= time.time()
            ):
                raise HTTPException(409, "Attempt expired or not assigned")
            error = p.get("error")
            result = p.get("result")
            if not error and job["action"] == "worker_score":
                expected = score_results(**job["payload"]["inputs"])
                if result != expected:
                    error = "Worker scoring contract mismatch"
            if not finish(
                store,
                job,
                "failed" if error else "succeeded",
                result if not error else None,
                error,
            ):
                raise HTTPException(409, "Stale result")
            return {"accepted": True}
        raise HTTPException(404, "Unknown worker operation")


def poll(client, identity, root):
    def send(action, p):
        response = client.post(f"/worker/{identity}/{action}", json=p)
        response.raise_for_status()
        return response.json()

    snapshot = machine(root)
    snapshot["id"] = identity
    send("heartbeat", snapshot)
    job = send("claim", {})["job"]
    if not job:
        return False
    message = dict(id=job["id"], attempt=job["attempt"])
    try:
        if job["action"] == "worker_probe":
            message["result"] = snapshot
        elif job["action"] == "worker_score":
            message["result"] = score_results(**job["payload"]["inputs"])
        else:
            raise ValueError("Unsupported remote operation")
    except Exception as exc:
        message["error"] = str(exc)
    send("finish", message)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("identity")
    parser.add_argument("--url", default="http://127.0.0.1:8790")
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if not re.fullmatch("[a-zA-Z0-9_-]+", args.identity):
        parser.error("Invalid worker name")
    url = httpx.URL(args.url)
    if url.host not in ("127.0.0.1", "localhost") and url.scheme != "https":
        parser.error("Use TLS or a loopback tunnel")
    with httpx.Client(
        base_url=args.url,
        headers={"Authorization": "Bearer " + os.environ["LORAFACTORY_WORKER_TOKEN"]},
        trust_env=False,
    ) as client:
        root = Store(args.data_dir)
        while True:
            poll(client, args.identity, root)
            if args.once:
                return
            time.sleep(3)


if __name__ == "__main__":
    main()
