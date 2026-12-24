"""Hide outputs during production, then queue for review at commit time."""

from .store import unpack


def ensure(db):
    db.execute("""CREATE TABLE IF NOT EXISTS unreleased_outputs (
      kind TEXT,output_id TEXT,job_id TEXT,attempt INTEGER,PRIMARY KEY(kind,output_id))""")


def stage(store, db, kind, output_id):
    if not getattr(store, "lease", None):
        return
    job = unpack(
        db.execute("SELECT * FROM jobs WHERE id=?", (store.lease[0],)).fetchone()
    )
    # A worker's private execution cache has no public readers. The centre
    # registers candidates only after verifying and accepting its uploads.
    if job["actor"].startswith("remote:"):
        return
    if (
        kind == "adapter"
        and job["action"] in ("factory_train", "trans_run", "conversion_job")
        or kind == "benchmark"
        and job["action"] == "benchmark_trial"
    ):
        db.execute(
            "INSERT OR REPLACE INTO unreleased_outputs VALUES(?,?,?,?)",
            (kind, output_id, *store.lease),
        )


def hidden(store, db, kind):
    from .approvals import hidden_db

    job_id, attempt = getattr(store, "lease", None) or ("", -1)
    staging = {
        r[0]
        for r in db.execute(
            "SELECT output_id FROM unreleased_outputs WHERE kind=? AND (job_id!=? OR attempt!=?)",
            (kind, job_id, attempt),
        )
    }
    return staging | hidden_db(db, kind)


def kit_dependency(db, job):
    """Return the release state of an adapter used by an automatic follow-up."""
    if not job.get("parent"):
        return None
    payload = job["payload"]
    if job["action"] == "trans_kit_job":
        adapter = payload["plan"]["adapter"]["id"]
    elif (
        job["action"] == "remote_execute"
        and payload.get("operation") == "trans_kit_prepare"
    ):
        adapter = payload["params"]["source_adapter_id"]
    else:
        return None
    candidate = db.execute(
        """SELECT status FROM approval_candidates
           WHERE kind='adapter' AND output_id=? AND job_id=?""",
        (adapter, job["parent"]),
    ).fetchone()
    if candidate:
        return candidate[0]
    # Legacy approved inputs have no candidate. Never consume an abandoned
    # staging record if the producing attempt failed before registration.
    if db.execute(
        "SELECT 1 FROM unreleased_outputs WHERE kind='adapter' AND output_id=?",
        (adapter,),
    ).fetchone():
        return "unavailable"
    return None


def finish(db, job, contributor):
    from .approvals import register_db

    args = (job["id"], job["attempt"])
    for kind, uid in db.execute(
        "SELECT kind,output_id FROM unreleased_outputs WHERE job_id=? AND attempt=?",
        args,
    ).fetchall():
        register_db(db, job, kind, uid, contributor)
    db.execute("DELETE FROM unreleased_outputs WHERE job_id=? AND attempt=?", args)
