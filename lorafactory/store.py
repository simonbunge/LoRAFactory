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

MODULES = (
    "catalog",
    "benchmark",
    "factory",
    "trans",
    "runtimes",
    "recovery",
    "profiles",
    "data",
    "workers",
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
    return re.sub(r"(?i)(Bearer\s+|hf_)[\w.-]+", "[redacted]", s)


def unpack(row):
    d = dict(row)
    for key in ("dependencies", "payload", "result"):
        if d.get(key):
            d[key] = json.loads(d[key])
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
        return record

    def get(self, id, kind=None):
        with self.db() as db:
            row = db.execute(
                "SELECT data,kind FROM records WHERE id=?", (id,)
            ).fetchone()
            if not row or (kind and row["kind"] != kind):
                raise ValueError(f"Missing {kind or 'record'} {id}")
            return json.loads(row[0])

    def list(self, kind=None):
        with self.db() as db:
            return [
                json.loads(row[0])
                for row in db.execute(
                    "SELECT data FROM records WHERE ? IS NULL OR kind=? ORDER BY created DESC,id",
                    (kind, kind),
                )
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
        with self.db() as db:
            return [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM events WHERE id>? AND (? IS NULL OR job_id=?) ORDER BY id LIMIT 500",
                    (after, job_id, job_id),
                )
            ]

    def enqueue(self, action, payload, dependencies=None):
        uid = uuid.uuid4().hex
        now = time.time()
        with self.db(True) as db:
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
            db.execute(
                """INSERT INTO jobs(id,action,payload,status,created,updated,dependencies,actor,worker,parent) VALUES(?,?,?,'queued',?,?,?,?,?,?)""",
                (
                    uid,
                    action,
                    encode(payload),
                    now,
                    now,
                    encode(dependencies or []),
                    getattr(local, "actor", "owner"),
                    payload.get("worker_id") or "local",
                    self.lease[0] if self.lease else None,
                ),
            )
            self.event(db, uid, "Queued")
        return self.job(uid)

    def job(self, id):
        with self.db() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (id,)).fetchone()
            if not row:
                raise ValueError(f"Unknown job {id}")
            return unpack(row)

    def jobs(self):
        with self.db() as db:
            return [
                unpack(r)
                for r in db.execute("SELECT * FROM jobs ORDER BY created DESC,id")
            ]

    def progress(self, job_id, fraction, message):
        with self.db(True) as db:
            db.execute(
                "UPDATE jobs SET progress=?,message=?,updated=? WHERE id=?",
                (max(0, min(1, float(fraction))), redact(message), time.time(), job_id),
            )
            self.event(db, job_id, message)

    def call(self, action, p):
        return handler(action).handle(self, action, p)

    def command(self, action, p, actor="owner", scopes=("*",), key=None):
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
            local.actor = actor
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
                local.actor = "owner"
                with self.db(True) as db:
                    db.execute(
                        "INSERT INTO audit(actor,action,digest,created,outcome) VALUES(?,?,?,?,?)",
                        (actor, action, digest, time.time(), outcome),
                    )
