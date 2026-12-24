"""Private output candidates and administrator release decisions."""

from __future__ import annotations

import json
import time

from .store import Conflict, encode, local

ACTIONS = {
    "approval_list": "admin",
    "approval_get": "admin",
    "approval_decide": "admin",
}
KINDS = ("adapter", "benchmark")
STATUSES = ("pending", "approved", "rejected")


def ensure(db):
    """Create additive tables. Existing outputs remain released."""
    db.execute("""CREATE TABLE IF NOT EXISTS approval_candidates (
        kind TEXT NOT NULL CHECK(kind IN ('adapter','benchmark')),
        output_id TEXT NOT NULL,
        status TEXT NOT NULL CHECK(status IN ('pending','approved','rejected')),
        job_id TEXT NOT NULL,
        attempt INTEGER NOT NULL,
        submitter TEXT NOT NULL,
        worker TEXT NOT NULL,
        contributor TEXT,
        lineage TEXT NOT NULL,
        created REAL NOT NULL,
        updated REAL NOT NULL,
        reviewer TEXT,
        reason TEXT,
        decided_at REAL,
        PRIMARY KEY(kind, output_id)
    )""")
    db.execute(
        "CREATE INDEX IF NOT EXISTS approval_submitter ON approval_candidates(submitter,status,created)"
    )
    db.execute("""CREATE TABLE IF NOT EXISTS approval_decisions (
        id INTEGER PRIMARY KEY,
        kind TEXT NOT NULL,
        output_id TEXT NOT NULL,
        decision TEXT NOT NULL,
        reviewer TEXT NOT NULL,
        reason TEXT,
        created REAL NOT NULL,
        FOREIGN KEY(kind, output_id) REFERENCES approval_candidates(kind, output_id)
    )""")


def _identity(kind, output_id):
    if kind not in KINDS:
        raise ValueError("Choose adapter or benchmark")
    if (
        not isinstance(output_id, str)
        or not output_id
        or len(output_id) > 256
        or "\x00" in output_id
    ):
        raise ValueError("Invalid candidate output ID")
    return kind, output_id


def _actor():
    return getattr(local, "actor", "owner")


def _admin(actor):
    return actor in ("owner", "mcp") or (
        isinstance(actor, str) and actor.startswith("admin:") and len(actor) > 6
    )


def _authorised(actor, submitter):
    return _admin(actor) or (
        isinstance(actor, str) and actor.startswith("user:") and actor == submitter
    )


def _candidate(row, history=None):
    value = dict(row)
    value["lineage"] = json.loads(value["lineage"])
    value["id"] = value["kind"] + ":" + value["output_id"]
    if history is not None:
        value["history"] = history
    return value


def register_db(db, job, kind, output_id, contributor=None):
    """Register one output while the producing job transaction is held.

    The job identity and lineage come from the persisted job row. Repeating the
    same registration is idempotent. An output cannot be reassigned to another
    job or a later attempt.
    """
    kind, output_id = _identity(kind, output_id)
    ensure(db)
    if not isinstance(job, dict) or not isinstance(job.get("id"), str):
        raise ValueError("Invalid producing job")
    row = db.execute("SELECT * FROM jobs WHERE id=?", (job["id"],)).fetchone()
    if (
        not row
        or row["attempt"] != job.get("attempt")
        or row["worker"] != job.get("worker")
    ):
        raise Conflict("Producing attempt changed")
    if row["status"] not in ("running", "succeeded", "failed"):
        raise ValueError("Producing attempt is unavailable")
    if row["status"] == "failed" and row["action"] != "remote_execute":
        raise ValueError("A failed local job cannot register an output")
    if contributor is not None and (
        not isinstance(contributor, str) or len(contributor) > 256
    ):
        raise ValueError("Invalid contributor")
    submitter = row["actor"]
    if submitter.startswith("campaign:"):
        campaign = db.execute(
            "SELECT json_extract(data,'$.submitted_by') FROM records WHERE kind='campaign' AND id=?",
            (submitter.split(":")[1],),
        ).fetchone()
        if campaign and campaign[0]:
            submitter = campaign[0]
    payload = json.loads(row["payload"] or "{}")
    now = time.time()
    existing = db.execute(
        "SELECT * FROM approval_candidates WHERE kind=? AND output_id=?",
        (kind, output_id),
    ).fetchone()
    if existing:
        if existing["job_id"] != row["id"] or existing["attempt"] != row["attempt"]:
            raise Conflict("Output identity belongs to a different producing attempt")
        if (
            existing["submitter"] != submitter
            or existing["worker"] != row["worker"]
            or existing["contributor"] != contributor
            or existing["lineage"] != encode(payload)
        ):
            raise Conflict("Candidate provenance changed")
        return _candidate(existing)
    db.execute(
        """INSERT INTO approval_candidates
        (kind,output_id,status,job_id,attempt,submitter,worker,contributor,lineage,created,updated)
        VALUES (?,?,'pending',?,?,?,?,?,?,?,?)""",
        (
            kind,
            output_id,
            row["id"],
            row["attempt"],
            submitter,
            row["worker"],
            contributor,
            encode(payload),
            now,
            now,
        ),
    )
    return _candidate(
        db.execute(
            "SELECT * FROM approval_candidates WHERE kind=? AND output_id=?",
            (kind, output_id),
        ).fetchone()
    )


def status(store, kind, output_id):
    """Return current state. An untracked pre-existing output is released."""
    _identity(kind, output_id)
    with store.db() as db:
        row = db.execute(
            "SELECT status FROM approval_candidates WHERE kind=? AND output_id=?",
            (kind, output_id),
        ).fetchone()
    return row[0] if row else "released"


def hidden_db(db, kind):
    """Return quarantined IDs for filtering ordinary discovery and selection."""
    if kind not in KINDS:
        raise ValueError("Choose adapter or benchmark")
    return {
        row[0]
        for row in db.execute(
            "SELECT output_id FROM approval_candidates WHERE kind=? AND status IN ('pending','rejected')",
            (kind,),
        )
    }


def _history(db, kind, output_id):
    return [
        dict(row)
        for row in db.execute(
            "SELECT decision,reviewer,reason,created FROM approval_decisions WHERE kind=? AND output_id=? ORDER BY id",
            (kind, output_id),
        )
    ]


def _get(db, actor, kind, output_id):
    _identity(kind, output_id)
    row = db.execute(
        "SELECT * FROM approval_candidates WHERE kind=? AND output_id=?",
        (kind, output_id),
    ).fetchone()
    if not row or not _authorised(actor, row["submitter"]):
        raise ValueError("Candidate is unavailable")
    return row


def _evidence(db, kind, output_id):
    if kind == "adapter":
        asset = db.execute(
            "SELECT id,name,kind,revision,manifest,metadata,created_at FROM catalog_assets WHERE id=? AND kind='adapter'",
            (output_id,),
        ).fetchone()
        if not asset:
            raise ValueError("Candidate adapter evidence is unavailable")
        item = dict(asset)
        item["manifest"] = json.loads(item["manifest"])
        item["metadata"] = json.loads(item["metadata"])
        item["manifest_digest"] = item["revision"]
        return {"asset": item}
    trial = db.execute(
        "SELECT data FROM records WHERE id=? AND kind='benchmark_result'", (output_id,)
    ).fetchone()
    if not trial:
        raise ValueError("Candidate trial evidence is unavailable")
    scores = [
        json.loads(row[0])
        for row in db.execute(
            "SELECT data FROM records WHERE kind='benchmark_score_pass' AND json_extract(data,'$.trial_id')=? ORDER BY created,id",
            (output_id,),
        )
    ]
    return {"trial": json.loads(trial[0]), "scores": scores}


def _list(db, actor, p):
    selection = p.get("status") or None
    kind = p.get("kind") or None
    if selection is not None and selection not in STATUSES:
        raise ValueError("Choose pending, approved or rejected")
    if kind is not None and kind not in KINDS:
        raise ValueError("Choose adapter or benchmark")
    offset, limit = p.get("offset", 0), p.get("limit", 100)
    if (
        type(offset) is not int
        or offset < 0
        or type(limit) is not int
        or not 1 <= limit <= 500
    ):
        raise ValueError("Use a non-negative offset and a limit from 1 to 500")
    if not _admin(actor) and not (
        isinstance(actor, str) and actor.startswith("user:") and len(actor) > 5
    ):
        raise PermissionError("An authenticated user is required")
    where = "(? OR submitter=?) AND (? IS NULL OR kind=?)"
    values = (int(_admin(actor)), actor, kind, kind)
    counts = {s: 0 for s in STATUSES}
    for row in db.execute(
        f"SELECT status,count(*) AS n FROM approval_candidates WHERE {where} GROUP BY status",
        values,
    ):
        counts[row["status"]] = row["n"]
    total = db.execute(
        f"SELECT count(*) FROM approval_candidates WHERE {where} AND (? IS NULL OR status=?)",
        (*values, selection, selection),
    ).fetchone()[0]
    rows = db.execute(
        f"SELECT * FROM approval_candidates WHERE {where} AND (? IS NULL OR status=?) ORDER BY created DESC,kind,output_id LIMIT ? OFFSET ?",
        (*values, selection, selection, limit, offset),
    ).fetchall()
    return {
        "items": [_candidate(row) for row in rows],
        "total": total,
        "counts": counts,
    }


def _decide(store, actor, p):
    if not _admin(actor):
        raise PermissionError(
            "Administrator authority is required to review candidates"
        )
    decision = p.get("decision")
    if decision not in ("approved", "rejected"):
        raise ValueError("Choose approved or rejected")
    reason = p.get("reason")
    if reason is not None and (not isinstance(reason, str) or len(reason) > 3000):
        raise ValueError("Decision reason must be at most 3000 characters")
    reason = reason.strip() if reason else ""
    if decision == "rejected" and not reason:
        raise ValueError("Give a reason for rejection")
    items = p.get("items")
    if not isinstance(items, list) or not 1 <= len(items) <= 1000:
        raise ValueError("Select between 1 and 1000 candidates")
    identities = []
    for item in items:
        if not isinstance(item, dict) or set(item) != {"kind", "output_id"}:
            raise ValueError("Each candidate needs its kind and output ID")
        identities.append(_identity(item["kind"], item["output_id"]))
    if len(set(identities)) != len(identities):
        raise ValueError("Each candidate can be selected only once")
    now = time.time()
    with store.db(True) as db:
        for kind, output_id in identities:
            row = _get(db, actor, kind, output_id)
            if row["status"] != "pending":
                raise Conflict("One or more candidates have already been reviewed")
            # The parent of a mixed remote batch can be retried while successful
            # children still await review. Use the recorded producing attempt,
            # never the newer attempt's outcome. Older jobs may lack a ledger.
            job = db.execute(
                """SELECT j.action,
                    CASE WHEN a.attempt IS NOT NULL THEN a.status
                         WHEN j.attempt=? THEN j.status END AS status
                   FROM jobs j LEFT JOIN attempts a
                     ON a.job_id=j.id AND a.attempt=? AND a.worker=j.worker
                   WHERE j.id=? AND j.worker=?""",
                (row["attempt"], row["attempt"], row["job_id"], row["worker"]),
            ).fetchone()
            if not job or not (
                job["status"] == "succeeded"
                or (job["action"] == "remote_execute" and job["status"] == "failed")
            ):
                raise Conflict("The producing attempt has not completed successfully")
            if decision == "approved":
                _evidence(db, kind, output_id)
        for kind, output_id in identities:
            if not db.execute(
                "UPDATE approval_candidates SET status=?,updated=?,reviewer=?,reason=?,decided_at=? WHERE kind=? AND output_id=? AND status='pending'",
                (decision, now, actor, reason or None, now, kind, output_id),
            ).rowcount:
                raise Conflict("One or more candidates have already been reviewed")
            db.execute(
                "INSERT INTO approval_decisions (kind,output_id,decision,reviewer,reason,created) VALUES (?,?,?,?,?,?)",
                (kind, output_id, decision, actor, reason or None, now),
            )
        result = [
            _candidate(_get(db, actor, kind, output_id), _history(db, kind, output_id))
            for kind, output_id in identities
        ]
    return {"items": result}


def handle(store, action, p):
    actor = _actor()
    if action == "approval_decide":
        return _decide(store, actor, p)
    with store.db() as db:
        if action == "approval_list":
            return _list(db, actor, p)
        if action == "approval_get":
            kind, output_id = _identity(p.get("kind"), p.get("output_id"))
            row = _get(db, actor, kind, output_id)
            return {
                "candidate": _candidate(row, _history(db, kind, output_id)),
                "evidence": _evidence(db, kind, output_id),
            }
    raise ValueError("Unknown approval action")
