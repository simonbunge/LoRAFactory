"""Contributors and durable, job-specific contribution records."""

import base64
import binascii
import time

ACTIONS = {
    "user_list": "read",
    "user_save": "admin",
    "user_disable": "admin",
    "user_enable": "admin",
    "user_local_set": "admin",
}

MAX_IMAGE = 256 * 1024


def ensure(db):
    db.execute("""CREATE TABLE IF NOT EXISTS contributor_credits (
        job_id TEXT PRIMARY KEY, user_id TEXT NOT NULL, worker_id TEXT NOT NULL,
        kind TEXT NOT NULL CHECK(kind IN ('training','benchmarking')), created REAL NOT NULL
    )""")


def _picture(value):
    if not value:
        return None
    if not isinstance(value, str) or len(value) > 4 * MAX_IMAGE // 3 + 40:
        raise ValueError("Profile picture must be at most 256 KiB")
    prefix, separator, encoded = value.partition(",")
    signatures = {
        "data:image/png;base64": lambda b: b.startswith(b"\x89PNG\r\n\x1a\n"),
        "data:image/jpeg;base64": lambda b: b.startswith(b"\xff\xd8\xff"),
        "data:image/webp;base64": lambda b: (
            b.startswith(b"RIFF") and b[8:12] == b"WEBP"
        ),
    }
    if not separator or prefix not in signatures:
        raise ValueError("Choose a PNG, JPEG or WebP profile picture")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError("Invalid profile picture") from exc
    if len(raw) > MAX_IMAGE or not signatures[prefix](raw):
        raise ValueError(
            "Profile picture content does not match its format or is too large"
        )
    return prefix + "," + base64.b64encode(raw).decode("ascii")


def initialize(store):
    with store.db(True) as db:
        ensure(db)


def credit_db(db, user_id, kind, contribution_id, worker_id="local"):
    """Record one completed job while holding the caller's SQLite writer lock."""
    if kind == "benchmark":
        kind = "benchmarking"
    if kind not in ("training", "benchmarking"):
        raise ValueError("Unknown contribution kind")
    if not db.execute(
        "SELECT 1 FROM records WHERE id=? AND kind='user'", (user_id,)
    ).fetchone():
        raise ValueError("Unknown contributor")
    row = db.execute(
        "SELECT status,action,payload FROM jobs WHERE id=?", (contribution_id,)
    ).fetchone()
    if not row or row[0] != "succeeded":
        raise ValueError("Only completed jobs can receive credit")
    if (kind == "training" and row[1] not in ("factory_train", "trans_run")) or (
        kind == "benchmarking" and row[1] != "benchmark_trial"
    ):
        raise ValueError("Job does not match the contribution kind")
    # Cross-LoRA projects weights and does not train an adapter.
    if kind == "training" and row[1] == "factory_train":
        import json

        payload = json.loads(row[2])
        if payload.get("plan", {}).get("method") == "cross_lora":
            return False
    db.execute(
        "INSERT OR IGNORE INTO contributor_credits VALUES (?,?,?,?,?)",
        (contribution_id, user_id, worker_id, kind, time.time()),
    )
    return True


def remote_credit_db(db, user_id, kind, job_id, child_id, worker_id):
    """Record a validated remote child completion once across retries."""
    import json

    if kind == "benchmark":
        kind = "benchmarking"
    if kind not in ("training", "benchmarking"):
        raise ValueError("Unknown contribution kind")
    if not isinstance(child_id, str) or not child_id or len(child_id) > 128:
        raise ValueError("Invalid remote contribution identity")
    row = db.execute(
        "SELECT status,action,payload,worker FROM jobs WHERE id=?", (job_id,)
    ).fetchone()
    if (
        not row
        or row[0] not in ("succeeded", "failed")
        or row[1] != "remote_execute"
        or row[3] != worker_id
    ):
        raise ValueError("Remote contribution is not a successful job for this worker")
    if row[0] == "failed":
        # A multi-cell batch can contain both successful and failed jobs.
        report = (
            json.loads(
                db.execute("SELECT result FROM jobs WHERE id=?", (job_id,)).fetchone()[
                    0
                ]
                or "null"
            )
            or {}
        )
        if not any(
            c["status"] == "succeeded" and (c.get("trial_id") or c["id"]) == child_id
            for c in report.get("children", [])
        ):
            raise ValueError("Failed or missing child cannot receive credit")
    payload = json.loads(row[2])
    operation = payload.get("operation")
    if kind == "benchmarking" and operation != "benchmark_launch":
        raise ValueError("Remote contribution is not a benchmark")
    if kind == "training" and operation not in (
        "factory_launch",
        "trans_launch",
        "recover_training",
    ):
        raise ValueError("Remote contribution is not training")
    if operation == "factory_launch":
        method = payload.get("params", {}).get("method", "direct_sft")
        if method == "cross_lora":
            return False
        if method not in ("direct_sft", "trans_lora"):
            raise ValueError("Unrecognized remote training method")
    if not db.execute(
        "SELECT 1 FROM records WHERE id=? AND kind='user'", (user_id,)
    ).fetchone():
        raise ValueError("Unknown contributor")
    identity = "remote:" + worker_id + ":" + child_id
    db.execute(
        "INSERT OR IGNORE INTO contributor_credits VALUES (?,?,?,?,?)",
        (identity, user_id, worker_id, kind, time.time()),
    )
    return True


def credit(store, user_id, kind, contribution_id, worker_id="local"):
    with store.db(True) as db:
        ensure(db)
        return credit_db(db, user_id, kind, contribution_id, worker_id)


def local_user(store):
    records = store.list("user_settings")
    return records[0].get("local_user_id") if records else None


def owner_id(store, worker_id):
    with store.db() as db:
        return owner_db(db, worker_id)


def owner_db(db, worker_id):
    import json

    if worker_id == "local":
        row = db.execute(
            "SELECT data FROM records WHERE id='user-settings' AND kind='user_settings'"
        ).fetchone()
        return json.loads(row[0]).get("local_user_id") if row else None
    if not db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='worker_credentials'"
    ).fetchone():
        return None
    row = db.execute(
        "SELECT user_id FROM worker_credentials WHERE identity=? AND revoked IS NULL",
        (worker_id,),
    ).fetchone()
    return row[0] if row else None


def handle(store, action, p):
    if action == "user_list":
        with store.db(True) as db:
            ensure(db)
            counts = {
                r[0]: {"training": r[1], "benchmarking": r[2]}
                for r in db.execute("""
                SELECT user_id, sum(kind='training'), sum(kind='benchmarking')
                FROM contributor_credits GROUP BY user_id""")
            }
        return {
            "users": [
                {
                    **r,
                    "role": r.get("role", "user"),
                    "contributions": counts.get(
                        r["id"], {"training": 0, "benchmarking": 0}
                    ),
                }
                for r in store.list("user")
            ],
            "local_user_id": local_user(store),
        }
    if action == "user_save":
        uid = p.get("id") or None
        existing = store.get(uid, "user") if uid else None
        name = p["name"].strip()
        if not name or len(name) > 100:
            raise ValueError("User name must contain 1 to 100 characters")
        role = p.get("role", (existing or {}).get("role", "user"))
        if role not in ("user", "admin"):
            raise ValueError("Choose user or admin as the role")
        picture = (
            _picture(p.get("picture"))
            if "picture" in p
            else (existing or {}).get("picture")
        )
        return store.put(
            "user",
            {
                "name": name,
                "picture": picture,
                "role": role,
                "enabled": True if existing is None else existing["enabled"],
            },
            uid,
        )
    if action in ("user_disable", "user_enable"):
        import json

        from .store import encode

        with store.db(True) as db:
            row = db.execute(
                "SELECT data FROM records WHERE id=? AND kind='user'", (p["id"],)
            ).fetchone()
            if not row:
                raise ValueError("Unknown user")
            user = json.loads(row[0])
            if action == "user_disable" and owner_db(db, "local") == user["id"]:
                settings = db.execute(
                    "SELECT data FROM records WHERE id='user-settings' AND kind='user_settings'"
                ).fetchone()
                if settings:
                    current = json.loads(settings[0])
                    current["local_user_id"] = None
                    db.execute(
                        "UPDATE records SET data=? WHERE id='user-settings'",
                        (encode(current),),
                    )
            user["enabled"] = action == "user_enable"
            db.execute(
                "UPDATE records SET data=? WHERE id=?", (encode(user), user["id"])
            )
            if (
                action == "user_disable"
                and db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='user_access_credentials'"
                ).fetchone()
            ):
                db.execute(
                    "UPDATE user_access_credentials SET revoked=? WHERE user_id=? AND revoked IS NULL",
                    (time.time(), user["id"]),
                )
            if action == "user_disable":
                if db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='worker_credentials'"
                ).fetchone():
                    from .device_auth import revoke_db

                    identities = db.execute(
                        "SELECT identity FROM worker_credentials WHERE user_id=? AND revoked IS NULL",
                        (user["id"],),
                    ).fetchall()
                    for credential in identities:
                        revoke_db(store, db, credential[0])
                if db.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='worker_device_codes'"
                ).fetchone():
                    db.execute(
                        "UPDATE worker_device_codes SET status='denied' WHERE user_id=? AND status='approved'",
                        (user["id"],),
                    )
            return user
    if action == "user_local_set":
        uid = p.get("id") or None
        if uid and not store.get(uid, "user")["enabled"]:
            raise ValueError("Choose an enabled user")
        return store.put("user_settings", {"local_user_id": uid}, "user-settings")
    raise ValueError("Unknown user operation")
