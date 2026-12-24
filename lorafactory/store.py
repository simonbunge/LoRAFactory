"""Transactional state shared by HTTP, MCP and supervised job processes."""

import contextlib
import hashlib
import json
import os
import re
import sqlite3
import threading
import time
import uuid
from importlib import import_module
from pathlib import Path

from . import retirement

MODULES = (
    "catalog",
    "benchmark",
    "factory",
    "trans",
    "runtimes",
    "engine_installs",
    "engines",
    "recovery",
    "profiles",
    "data",
    "workers",
    "users",
    "accounts",
    "approvals",
    "campaigns",
    "device_auth",
    "workloads",
    "distributed",
    "conversion",
    "analysis",
    "experiments",
    "system",
)
local = threading.local()
commands_lock = threading.RLock()


def modules():
    for name in MODULES:
        if (Path(__file__).parent / (name + ".py")).exists():
            yield import_module("." + name, __package__)


def actions():
    return {k: v for mod in modules() for k, v in getattr(mod, "ACTIONS", {}).items()}


def handler(action):
    for mod in modules():
        if action in getattr(mod, "ACTIONS", {}):
            return mod
    raise ValueError(f"Unknown action {action}")


def encode(data):
    return json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":"))


def redact(message):
    s = str(message)
    for k, v in os.environ.items():
        if (
            k.startswith("LF_CREDENTIAL_")
            or k.endswith(("_TOKEN", "_PASSWORD", "_SECRET", "_API_KEY"))
        ) and len(v) > 3:
            s = s.replace(v, "[redacted]")
    return re.sub(r"(?i)(Bearer\s+|hf_|lfu_)[\w.-]+", "[redacted]", s)


def unpack(row):
    d = dict(row)
    for key in ("dependencies", "payload", "result"):
        if d.get(key):
            d[key] = json.loads(d[key])
    if "action" in d and "payload" in d:
        retired = retirement.reason(d["action"], d["payload"])
        if retired:
            d["retired_reason"] = retired
    return d


class Conflict(ValueError):
    pass


class PauseJob(ValueError):
    pass


class Store:
    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        self.imports = self.root / "imports"
        self.root.mkdir(mode=0o700, parents=True, exist_ok=True)
        self.imports.mkdir(exist_ok=True)
        self.path = self.root / "factory.sqlite3"
        self.lease = None
        with self.db() as db:
            db.execute("pragma journal_mode=WAL")
            version = db.execute("pragma user_version").fetchone()[0]
            if version > 1:
                raise ValueError("Database created by newer LoRAFactory")
            if version == 0:
                db.executescript("""
                BEGIN IMMEDIATE;
                CREATE TABLE IF NOT EXISTS records(id TEXT PRIMARY KEY,kind TEXT,created REAL,data TEXT);
                CREATE INDEX IF NOT EXISTS by_kind ON records(kind,created);
                CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY, action TEXT,payload TEXT,status TEXT,progress REAL DEFAULT 0,message TEXT DEFAULT '',attempt INTEGER DEFAULT 0,created REAL,updated REAL,dependencies TEXT,result TEXT,error TEXT,actor TEXT,worker TEXT,lease REAL,pid INTEGER,parent TEXT);
                CREATE INDEX IF NOT EXISTS by_state ON jobs(status,created);
                CREATE TABLE IF NOT EXISTS attempts(job_id TEXT,attempt INTEGER,worker TEXT,started REAL,finished REAL,status TEXT,error TEXT,PRIMARY KEY(job_id,attempt));
                CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY,job_id TEXT,message TEXT,created REAL);
                CREATE TABLE IF NOT EXISTS requests(actor TEXT,action TEXT,key TEXT,digest TEXT,response TEXT,PRIMARY KEY(actor,action,key));
                CREATE TABLE IF NOT EXISTS audit(id INTEGER PRIMARY KEY,actor TEXT,action TEXT,digest TEXT,created REAL,outcome TEXT);
                CREATE TABLE IF NOT EXISTS workers(id TEXT PRIMARY KEY,snapshot TEXT,heartbeat REAL);
                PRAGMA user_version=1;
                COMMIT;
                """)

            db.execute(
                "CREATE TABLE IF NOT EXISTS job_owners(job_id TEXT PRIMARY KEY, user_id TEXT)"
            )
            db.execute("CREATE INDEX IF NOT EXISTS jobs_by_actor ON jobs(actor,action)")

            from . import approvals, release_gate

            approvals.ensure(db)
            release_gate.ensure(db)

    @staticmethod
    def attribute(db, uid, worker):
        from .users import owner_db

        db.execute("INSERT INTO job_owners VALUES(?,?)", (uid, owner_db(db, worker)))

    @contextlib.contextmanager
    def db(self, write=False):
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                if write:
                    db.execute("BEGIN IMMEDIATE")
                    if (
                        self.lease
                        and not db.execute(
                            "SELECT 1 FROM jobs WHERE id=? AND attempt=? AND status='running'",
                            self.lease,
                        ).fetchone()
                    ):
                        raise Conflict("Attempt no longer active")
                yield db
        finally:
            db.close()

    def put(self, kind, data, id=None):
        uid = id or uuid.uuid4().hex
        with self.db(True) as db:
            row = db.execute(
                "SELECT kind,created FROM records WHERE id=?", (uid,)
            ).fetchone()
            if row and row["kind"] != kind:
                raise Conflict("Record kind mismatch")
            created = row["created"] if row else time.time()
            record = dict(data, id=uid, kind=kind, created=created)
            db.execute(
                "INSERT OR REPLACE INTO records VALUES (?,?,?,?)",
                (uid, kind, created, encode(record)),
            )
            if kind == "benchmark_result":
                from .release_gate import stage

                stage(self, db, "benchmark", uid)
        return record

    def get(self, id, kind=None):
        with self.db() as db:
            db.execute("BEGIN")
            row = db.execute(
                "SELECT data,kind FROM records WHERE id=?", (id,)
            ).fetchone()
            if not row or (kind and row["kind"] != kind):
                raise ValueError(f"Missing {kind or 'record'} {id}")
            record = json.loads(row[0])
            if row["kind"] in ("benchmark_result", "benchmark_score_pass"):
                from .release_gate import hidden

                trial_id = (
                    id if row["kind"] == "benchmark_result" else record["trial_id"]
                )
                if trial_id in hidden(self, db, "benchmark"):
                    raise ValueError("Benchmark result is unavailable")
            return record

    def list(self, kind=None):
        with self.db() as db:
            unavailable = set()
            if kind in (None, "benchmark_result", "benchmark_score_pass"):
                from .release_gate import hidden

                # Read visibility and records from one SQLite snapshot. A
                # worker can register a new private result between queries.
                db.execute("BEGIN")
                unavailable = hidden(self, db, "benchmark")
            return [
                json.loads(row[0])
                for row in db.execute(
                    "SELECT data,kind,id FROM records WHERE ? IS NULL OR kind=? ORDER BY created DESC,id",
                    (kind, kind),
                )
                if not unavailable
                or row["kind"] not in ("benchmark_result", "benchmark_score_pass")
                or (
                    row["id"]
                    if row["kind"] == "benchmark_result"
                    else json.loads(row[0]).get("trial_id")
                )
                not in unavailable
            ]

    def delete(self, id):
        with self.db(True) as db:
            db.execute("DELETE FROM records WHERE id=?", (id,))

    def event(self, db, id, message):
        db.execute(
            "INSERT INTO events(job_id,message,created) VALUES (?,?,?)",
            (id, redact(message), time.time()),
        )

    def events(self, after=0, job_id=None):
        from .access import actor, private_jobs

        principal = actor() if private_jobs() else None
        with self.db() as db:
            return [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM events WHERE id>? AND (? IS NULL OR job_id=?) AND (? IS NULL OR job_id IN (SELECT id FROM jobs WHERE actor=?)) ORDER BY id LIMIT 500",
                    (after, job_id, job_id, principal, principal),
                )
            ]

    def enqueue(self, action, payload, dependencies=None):
        uid = uuid.uuid4().hex
        with self.db(True) as db:
            from .access import check_enqueue

            check_enqueue(db, action, payload)
            if (
                action == "watch_scan"
                and db.execute(
                    """SELECT 1 FROM jobs WHERE action='watch_scan'
              AND status IN ('queued','running','paused','blocked')
              AND json_extract(payload,'$.watch_id')=?""",
                    (payload["watch_id"],),
                ).fetchone()
            ):
                raise Conflict("A scan for this watch is already active")
            for dep in dependencies or []:
                if not db.execute("SELECT 1 FROM jobs WHERE id=?", (dep,)).fetchone():
                    raise ValueError(f"Unknown dependency {dep}")
            self.insert_job(
                db,
                uid,
                action,
                payload,
                getattr(local, "actor", "owner"),
                self.lease[0] if self.lease else None,
                dependencies,
            )
        return self.job(uid)

    def insert_job(self, db, uid, action, payload, actor, parent, dependencies=None):
        """Insert a validated assignment within the caller's transaction."""
        retirement.reject(action, payload)
        now = time.time()
        worker = payload.get("worker_id") or "local"
        db.execute(
            """INSERT INTO jobs(id,action,payload,status,created,updated,dependencies,actor,worker,parent)
               VALUES(?,?,?,'queued',?,?,?,?,?,?)""",
            (
                uid,
                action,
                encode(payload),
                now,
                now,
                encode(dependencies or []),
                actor,
                worker,
                parent,
            ),
        )
        self.attribute(db, uid, worker)
        self.event(db, uid, "Queued")

    def job(self, id):
        with self.db() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (id,)).fetchone()
            if not row:
                raise ValueError(f"Unknown job {id}")
            return unpack(row)

    def jobs(self):
        from .access import actor, private_jobs

        principal = actor() if private_jobs() else None
        with self.db() as db:
            return [
                unpack(r)
                for r in db.execute(
                    "SELECT * FROM jobs WHERE ? IS NULL OR actor=? ORDER BY created DESC,id",
                    (principal, principal),
                )
            ]

    def progress(self, job_id, fraction, message):
        with self.db(True) as db:
            db.execute(
                "UPDATE jobs SET progress=?,message=?,updated=? WHERE id=?",
                (max(0, min(1, float(fraction))), redact(message), time.time(), job_id),
            )
            self.event(db, job_id, message)

    def call(self, action, p):
        retirement.reject(action, p)
        return handler(action).handle(self, action, p)

    def command(self, action, p, actor="owner", scopes=("*",), key=None):
        from . import access

        if key and action == "account_issue":
            raise ValueError(
                "Do not supply an idempotency key for one-time credentials"
            )
        previous = getattr(local, "actor", "owner")
        restricted = getattr(local, "restricted_mcp", False)
        local.actor = actor
        local.restricted_mcp = actor == "mcp" and not set(scopes).intersection(
            {"admin", "*"}
        )
        try:
            retirement.reject(action, p)
            access.authorize(self, action, p, actor, scopes)
            if action == "recover_training" or (
                action == "control" and p.get("action") in ("retry", "resume")
            ):
                original = self.job(p["id"])
                retirement.reject(original["action"], original["payload"])
            result = self._command(action, p, actor, scopes, key)
            return access.filter_result(self, action, result)
        finally:
            local.actor = previous
            local.restricted_mcp = restricted

    def _command(self, action, p, actor, scopes, key):
        scope = actions().get(action)
        if action == "control" and p.get("id"):
            original = self.job(p["id"])["action"]
            original_scope = actions().get(original)
            if (
                original_scope in ("admin", "publish", "delete")
                and "*" not in scopes
                and original_scope not in scopes
            ):
                raise PermissionError(
                    f"{original_scope} permission required for this job"
                )
        if not scope:
            raise ValueError(f"Unknown action {action}")
        if "*" not in scopes and scope not in scopes:
            raise PermissionError(f"{scope} permission required")
        digest = hashlib.sha256(encode(p).encode()).hexdigest()
        if scope == "read":
            return self.call(action, p)
        with commands_lock:
            if key:
                with self.db() as db:
                    row = db.execute(
                        "SELECT * FROM requests WHERE actor=? AND action=? AND key=?",
                        (actor, action, key),
                    ).fetchone()
                    if row:
                        if row["digest"] != digest:
                            raise Conflict(
                                "Request key already used with different inputs"
                            )
                        return json.loads(row["response"])
            outcome = "failed"
            try:
                result = self.call(action, p)
                if key:
                    with self.db(True) as db:
                        db.execute(
                            "INSERT INTO requests VALUES(?,?,?,?,?)",
                            (actor, action, key, digest, encode(result)),
                        )
                outcome = "accepted"
                return result
            finally:
                with self.db(True) as db:
                    db.execute(
                        "INSERT INTO audit(actor,action,digest,created,outcome) VALUES(?,?,?,?,?)",
                        (actor, action, digest, time.time(), outcome),
                    )
