"""Device-code enrollment for LoRAFactory workers.

This is an application-specific authorization flow inspired by RFC 8628. It is
not an OAuth server and does not authenticate with an external provider.
"""

import hashlib
import hmac
import os
import re
import secrets
import time
from pathlib import Path

ACTIONS = {
    "device_review": "admin",
    "device_approve": "admin",
    "device_deny": "admin",
    "device_revoke": "admin",
    "device_list": "admin",
}
LIFETIME = 600
INTERVAL = 5
IDENTITY = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
CODE = re.compile(r"^[A-Z2-9]{4}-[A-Z2-9]{4}$")
ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def _hash(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def ensure(db):
    db.execute("""CREATE TABLE IF NOT EXISTS worker_device_codes (
        device_hash TEXT PRIMARY KEY, code_hash TEXT NOT NULL UNIQUE,
        identity TEXT NOT NULL, name TEXT NOT NULL, created REAL NOT NULL,
        expires REAL NOT NULL, status TEXT NOT NULL, user_id TEXT,
        last_poll REAL, failed_attempts INTEGER NOT NULL DEFAULT 0
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS worker_credentials (
        identity TEXT PRIMARY KEY, token_hash TEXT NOT NULL, user_id TEXT NOT NULL,
        created REAL NOT NULL, revoked REAL
    )""")
    db.execute("""CREATE TABLE IF NOT EXISTS worker_device_requests (
        ip TEXT NOT NULL, created REAL NOT NULL
    )""")


def attach(app, store):
    from fastapi import HTTPException, Request, Response
    from pydantic import BaseModel, ConfigDict

    class RequestDevice(BaseModel):
        model_config = ConfigDict(extra="forbid", strict=True)
        identity: str
        name: str

    class RequestToken(BaseModel):
        model_config = ConfigDict(extra="forbid", strict=True)
        device_code: str

    with store.db(True) as db:
        ensure(db)

    @app.post("/device/authorize")
    def authorize(request: Request, response: Response, p: RequestDevice):
        if not IDENTITY.fullmatch(p.identity) or p.identity in ("local", "auto"):
            raise HTTPException(400, "Invalid worker identity")
        name = p.name.strip()
        if not name or len(name) > 100 or any(ord(c) < 32 for c in name):
            raise HTTPException(400, "Invalid worker name")
        now = time.time()
        device = secrets.token_urlsafe(32)
        short = "".join(secrets.choice(ALPHABET) for _ in range(8))
        user_code = short[:4] + "-" + short[4:]
        peer = request.client.host if request.client else "unknown"
        with store.db(True) as db:
            ensure(db)
            db.execute(
                "DELETE FROM worker_device_requests WHERE created<?", (now - 60,)
            )
            if (
                db.execute(
                    "SELECT count(*) FROM worker_device_requests WHERE ip=?", (peer,)
                ).fetchone()[0]
                >= 10
            ):
                raise HTTPException(429, "Too many requests. Try again later.")
            if (
                db.execute(
                    "SELECT count(*) FROM worker_device_codes WHERE status='pending' AND expires>?",
                    (now,),
                ).fetchone()[0]
                >= 500
            ):
                raise HTTPException(429, "Too many pending device requests")
            if db.execute(
                "SELECT 1 FROM worker_credentials WHERE identity=? AND revoked IS NULL",
                (p.identity,),
            ).fetchone():
                raise HTTPException(409, "Worker identity is already authorized")
            db.execute(
                "DELETE FROM worker_device_codes WHERE expires<?", (now - LIFETIME,)
            )
            db.execute("INSERT INTO worker_device_requests VALUES (?,?)", (peer, now))
            db.execute(
                "INSERT INTO worker_device_codes(device_hash,code_hash,identity,name,created,expires,status) VALUES(?,?,?,?,?,?,'pending')",
                (
                    _hash(device),
                    _hash(user_code),
                    p.identity,
                    name,
                    now,
                    now + LIFETIME,
                ),
            )
        response.headers["Cache-Control"] = "no-store"
        return {
            "device_code": device,
            "user_code": user_code,
            "verification_uri": getattr(app.state, "verification_uri", None)
            or str(request.base_url).rstrip("/") + "/#users",
            "expires_in": LIFETIME,
            "interval": INTERVAL,
        }

    @app.post("/device/token")
    def token(p: RequestToken, response: Response):
        if len(p.device_code) > 100:
            raise HTTPException(400, "Invalid device code")
        now = time.time()
        # Commit rate and code state before returning the outcome.
        outcome = {"error": "expired_token"}
        with store.db(True) as db:
            row = db.execute(
                "SELECT * FROM worker_device_codes WHERE device_hash=?",
                (_hash(p.device_code),),
            ).fetchone()
            if row and row["expires"] > now:
                if row["last_poll"] and now - row["last_poll"] < INTERVAL:
                    outcome = {"error": "slow_down", "interval": INTERVAL}
                elif row["status"] == "pending":
                    db.execute(
                        "UPDATE worker_device_codes SET last_poll=? WHERE device_hash=?",
                        (now, row["device_hash"]),
                    )
                    outcome = {"error": "authorization_pending", "interval": INTERVAL}
                elif row["status"] == "denied":
                    outcome = {"error": "access_denied"}
                elif row["status"] == "approved":
                    if db.execute(
                        "SELECT 1 FROM worker_credentials WHERE identity=? AND revoked IS NULL",
                        (row["identity"],),
                    ).fetchone():
                        db.execute(
                            "UPDATE worker_device_codes SET status='denied' WHERE device_hash=?",
                            (row["device_hash"],),
                        )
                        outcome = {"error": "access_denied"}
                    else:
                        token = secrets.token_urlsafe(48)
                        db.execute(
                            "INSERT OR REPLACE INTO worker_credentials VALUES(?,?,?,?,NULL)",
                            (row["identity"], _hash(token), row["user_id"], now),
                        )
                        db.execute(
                            "UPDATE worker_device_codes SET status='consumed' WHERE device_hash=?",
                            (row["device_hash"],),
                        )
                        outcome = {
                            "access_token": token,
                            "token_type": "Bearer",
                            "identity": row["identity"],
                            "user_id": row["user_id"],
                        }
        response.headers["Cache-Control"] = "no-store"
        return outcome


def _review(db, code):
    code = str(code).strip().upper().replace(" ", "")
    if not CODE.fullmatch(code):
        raise ValueError("Enter the eight-character code shown by the worker")
    row = db.execute(
        "SELECT * FROM worker_device_codes WHERE code_hash=?", (_hash(code),)
    ).fetchone()
    if not row or row["status"] != "pending" or row["expires"] <= time.time():
        raise ValueError("Device code is invalid, expired or already used")
    return row


def revoke_db(store, db, identity):
    if not db.execute(
        "UPDATE worker_credentials SET revoked=? WHERE identity=? AND revoked IS NULL",
        (time.time(), identity),
    ).rowcount:
        raise ValueError("No active worker credential")
    db.execute("UPDATE workers SET heartbeat=0 WHERE id=?", (identity,))
    for job in db.execute(
        "SELECT id,attempt,status FROM jobs WHERE worker=? AND status IN ('running','queued','paused','blocked')",
        (identity,),
    ).fetchall():
        now = time.time()
        if job["status"] == "running":
            db.execute(
                "UPDATE attempts SET status='cancelled',finished=? WHERE job_id=? AND attempt=?",
                (now, job["id"], job["attempt"]),
            )
        db.execute(
            "UPDATE jobs SET status='cancelled',message='Worker revoked',updated=?,lease=NULL WHERE id=?",
            (now, job["id"]),
        )
        store.event(db, job["id"], "Worker revoked")


def handle(store, action, p):
    from .store import Conflict

    if action == "device_list":
        with store.db(True) as db:
            ensure(db)
            return {
                "workers": [
                    dict(r)
                    for r in db.execute(
                        "SELECT identity,user_id,created,revoked FROM worker_credentials ORDER BY created DESC"
                    )
                ]
            }
    with store.db(True) as db:
        ensure(db)
        if action == "device_revoke":
            identity = p["identity"]
            revoke_db(store, db, identity)
            return {"identity": identity, "revoked": True}
        row = _review(db, p["code"])
        if action == "device_review":
            return {
                "identity": row["identity"],
                "name": row["name"],
                "expires": row["expires"],
            }
        if action == "device_deny":
            db.execute(
                "UPDATE worker_device_codes SET status='denied' WHERE device_hash=?",
                (row["device_hash"],),
            )
            return {"identity": row["identity"], "status": "denied"}
        if action == "device_approve":
            user = db.execute(
                "SELECT data FROM records WHERE id=? AND kind='user'", (p["user_id"],)
            ).fetchone()
            import json

            if not user or not json.loads(user[0]).get("enabled"):
                raise ValueError("Choose an enabled user")
            if db.execute(
                "SELECT 1 FROM worker_credentials WHERE identity=? AND revoked IS NULL",
                (row["identity"],),
            ).fetchone():
                raise Conflict("This worker already has a credential")
            db.execute(
                "UPDATE worker_device_codes SET status='approved',user_id=? WHERE device_hash=?",
                (p["user_id"], row["device_hash"]),
            )
            return {
                "identity": row["identity"],
                "status": "approved",
                "user_id": p["user_id"],
            }
    raise ValueError("Unknown worker authorization operation")


def authorized(store, identity, token):
    if not isinstance(token, str) or len(token) > 200:
        return False
    with store.db(True) as db:
        ensure(db)
        row = db.execute(
            """SELECT c.token_hash,c.revoked,u.data FROM worker_credentials c
                          JOIN records u ON u.id=c.user_id AND u.kind='user' WHERE c.identity=?""",
            (identity,),
        ).fetchone()
    import json

    return bool(
        row
        and row["revoked"] is None
        and json.loads(row["data"]).get("enabled")
        and hmac.compare_digest(row["token_hash"], _hash(token))
    )


def worker_user(store, identity):
    with store.db(True) as db:
        ensure(db)
        row = db.execute(
            "SELECT user_id FROM worker_credentials WHERE identity=? AND revoked IS NULL",
            (identity,),
        ).fetchone()
    return row[0] if row else None


def managed(store, identity):
    """Identify any enrollment, including revoked tokens, before legacy fallback."""
    with store.db() as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='worker_credentials'"
        ).fetchone():
            return False
        return bool(
            db.execute(
                "SELECT 1 FROM worker_credentials WHERE identity=?", (identity,)
            ).fetchone()
        )


def credential_path(data_dir):
    return Path(data_dir).expanduser().resolve() / "worker-credential.json"


def load_token(data_dir, identity, url):
    import json

    import httpx

    path = credential_path(data_dir)
    if not path.is_file() or path.is_symlink():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["identity"] != identity or data["server"].rstrip("/") != str(
            httpx.URL(url)
        ).rstrip("/"):
            raise ValueError(
                "Worker credential belongs to a different identity or server"
            )
        if not isinstance(data["token"], str) or not data["token"]:
            raise ValueError("Worker credential is invalid")
        return data["token"]
    except (ValueError, KeyError, TypeError) as exc:
        raise ValueError("Worker credential cannot be used: " + str(exc)) from exc


def enroll(client, identity, data_dir):
    """Print a short code and wait for approval, then save a private worker token."""
    import json
    import platform

    if not IDENTITY.fullmatch(identity) or identity in ("local", "auto"):
        raise ValueError("Invalid worker identity")
    if credential_path(data_dir).exists():
        raise ValueError(
            "Worker credential already exists. Preserve it or remove it before enrolling again."
        )
    # The poll interval coincides with the server's idle timeout. Finish
    # each exchange on its own connection so a poll cannot race a TLS close.
    headers = {"Connection": "close"}
    response = client.post(
        "/device/authorize",
        headers=headers,
        json={"identity": identity, "name": platform.node() or identity},
    )
    response.raise_for_status()
    device = response.json()
    print(
        f"Ask an administrator to open {device['verification_uri']} and enter {device['user_code']}",
        flush=True,
    )
    deadline = time.monotonic() + device["expires_in"]
    interval = device["interval"]
    while time.monotonic() < deadline:
        time.sleep(interval)
        response = client.post(
            "/device/token",
            json={"device_code": device["device_code"]},
            headers=headers,
        )
        response.raise_for_status()
        result = response.json()
        if result.get("access_token"):
            path = credential_path(data_dir)
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            fd = os.open(path, flags, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as out:
                json.dump(
                    {
                        "identity": identity,
                        "server": str(client.base_url).rstrip("/"),
                        "token": result["access_token"],
                    },
                    out,
                )
            return result["access_token"]
        if result.get("error") == "slow_down":
            interval += INTERVAL
        elif result.get("error") != "authorization_pending":
            raise ValueError("Worker authorization denied or expired")
    raise TimeoutError("Worker authorization expired")
