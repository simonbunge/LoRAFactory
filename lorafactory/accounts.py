"""Revocable credentials for user access to the coordinator."""

import hashlib
import hmac
import json
import secrets
import time

ACTIONS = {"account_list": "admin", "account_issue": "admin", "account_revoke": "admin"}
_PREFIX = "lfu_"


def ensure(db):
    db.execute("""CREATE TABLE IF NOT EXISTS user_access_credentials (
        user_id TEXT PRIMARY KEY, token_hash TEXT NOT NULL UNIQUE,
        issued REAL NOT NULL, revoked REAL
    )""")


def _hash(token):
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _user(db, user_id):
    row = db.execute(
        "SELECT data FROM records WHERE id=? AND kind='user'", (user_id,)
    ).fetchone()
    if not row:
        raise ValueError("Unknown user")
    user = json.loads(row[0])
    if user.get("role", "user") not in ("user", "admin"):
        raise ValueError("Invalid stored user role")
    return user


def handle(store, action, p):
    with store.db(True) as db:
        ensure(db)
        if action == "account_list":
            return {
                "accounts": [
                    dict(r)
                    for r in db.execute(
                        "SELECT user_id,issued,revoked FROM user_access_credentials ORDER BY issued DESC"
                    )
                ]
            }
        user = _user(db, p["id"])
        if action == "account_issue":
            if not user.get("enabled"):
                raise ValueError("Enable this user before issuing access")
            token = _PREFIX + secrets.token_urlsafe(48)
            now = time.time()
            db.execute(
                "INSERT OR REPLACE INTO user_access_credentials VALUES (?,?,?,NULL)",
                (user["id"], _hash(token), now),
            )
            return {
                "user_id": user["id"],
                "name": user["name"],
                "role": user.get("role", "user"),
                "token": token,
            }
        if action == "account_revoke":
            now = time.time()
            if not db.execute(
                "UPDATE user_access_credentials SET revoked=? WHERE user_id=? AND revoked IS NULL",
                (now, user["id"]),
            ).rowcount:
                raise ValueError("This user has no active access credential")
            return {"user_id": user["id"], "revoked": True}
    raise ValueError("Unknown account operation")


def authenticate(store, token):
    """Validate a bearer token and return an actor with its current role."""
    if not isinstance(token, str) or not token.startswith(_PREFIX) or len(token) > 200:
        raise PermissionError("Invalid or revoked user access")
    candidate = _hash(token)
    with store.db() as db:
        if not db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='user_access_credentials'"
        ).fetchone():
            raise PermissionError("Invalid or revoked user access")
        row = db.execute(
            "SELECT user_id,token_hash FROM user_access_credentials WHERE token_hash=? AND revoked IS NULL",
            (candidate,),
        ).fetchone()
        if not row or not hmac.compare_digest(row["token_hash"], candidate):
            raise PermissionError("Invalid or revoked user access")
        try:
            user = _user(db, row["user_id"])
        except ValueError as exc:
            raise PermissionError("Invalid or revoked user access") from exc
        if not user.get("enabled"):
            raise PermissionError("Invalid or revoked user access")
        role = user.get("role", "user")
        return f"{role}:{user['id']}"


def profile(store, actor):
    """Return the current profile. A stale role must be reauthenticated."""
    if actor in ("owner", "mcp"):
        return {
            "id": actor,
            "name": "Owner" if actor == "owner" else "MCP",
            "role": "admin",
            "picture": None,
        }
    if not isinstance(actor, str) or ":" not in actor:
        raise PermissionError("Invalid user session")
    role, user_id = actor.split(":", 1)
    if role not in ("user", "admin"):
        raise PermissionError("Invalid user session")
    with store.db() as db:
        try:
            user = _user(db, user_id)
        except ValueError as exc:
            raise PermissionError("Invalid user session") from exc
    if not user.get("enabled") or user.get("role", "user") != role:
        raise PermissionError("User session changed or was disabled")
    return {
        "id": user["id"],
        "name": user["name"],
        "role": role,
        "picture": user.get("picture"),
    }
