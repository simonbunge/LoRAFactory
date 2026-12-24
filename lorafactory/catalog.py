"""Persistent catalogue of immutable local snapshots and their physical copies.

The catalogue owns no background threads.  Long running acquisition should be invoked
by the application's job executor, with a preview digest supplied at execution time.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def manifest(path: str | Path) -> dict[str, Any]:
    """Build a stable content inventory. Symlinks are rejected, including nested ones."""
    root = Path(path).expanduser().absolute()
    if root.is_symlink() or not root.exists():
        raise ValueError("Source does not exist or is a symlink")
    if root.is_file():
        files = [(root.name, root)]
    elif root.is_dir():
        files = []
        for directory, dirnames, filenames in os.walk(root, followlinks=False):
            base = Path(directory)
            for name in dirnames:
                if (base / name).is_symlink():
                    raise ValueError(f"Symlinks are not supported: {base / name}")
            for name in filenames:
                file = base / name
                if file.is_symlink() or not file.is_file():
                    raise ValueError(f"Only regular files are supported: {file}")
                files.append((file.relative_to(root).as_posix(), file))
    else:
        raise ValueError("Source must be a file or directory")
    if not files:
        raise ValueError("Source contains no files")
    entries = [
        {"path": name, "size": file.stat().st_size, "sha256": _hash_file(file)}
        for name, file in sorted(files)
    ]
    digest = hashlib.sha256(_json(entries).encode()).hexdigest()
    return {"files": entries, "digest": digest, "size": sum(e["size"] for e in entries)}


def _adapter_metadata(path: Path) -> dict[str, Any]:
    config = (
        path / "adapter_config.json"
        if path.is_dir()
        else path.parent / "adapter_config.json"
    )
    metadata: dict[str, Any] = {
        "origin": "imported",
        "production_method": "unknown",
        "declared_base": None,
        "base_revision": None,
        "training_data": "unknown",
        "compatibility": "unverified",
    }
    if config.is_file() and not config.is_symlink():
        try:
            parsed = json.loads(config.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                raise ValueError("adapter config must be an object")
            metadata.update(
                {
                    "declared_base": parsed.get("base_model_name_or_path"),
                    "base_revision": parsed.get("revision"),
                    "rank": parsed.get("r"),
                    "alpha": parsed.get("lora_alpha"),
                    "targets": parsed.get("target_modules"),
                    "adapter_type": parsed.get("peft_type"),
                }
            )
        except (ValueError, OSError) as exc:
            metadata["configuration_error"] = str(exc)
    return metadata


class Catalog:
    """Catalogue tables can share the application's SQLite database."""

    def __init__(self, store):
        self.store = store
        self.data_dir = Path(store.root).expanduser().absolute()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.artifact_dir = self.data_dir / "artifacts"
        self.artifact_dir.mkdir(exist_ok=True)
        with self._connect(True) as db:
            from . import approvals, release_gate

            approvals.ensure(db)
            release_gate.ensure(db)
            schema = """
                CREATE TABLE IF NOT EXISTS catalog_assets (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL,
                    source TEXT NOT NULL, revision TEXT NOT NULL, manifest TEXT NOT NULL,
                    metadata TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS catalog_replicas (
                    id TEXT PRIMARY KEY, asset_id TEXT NOT NULL REFERENCES catalog_assets(id),
                    path TEXT NOT NULL, linked INTEGER NOT NULL, status TEXT NOT NULL,
                    verified_at TEXT, created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS catalog_replicas_asset ON catalog_replicas(asset_id);
                CREATE TABLE IF NOT EXISTS catalog_leases (
                    replica_id TEXT NOT NULL REFERENCES catalog_replicas(id),
                    owner TEXT NOT NULL, PRIMARY KEY(replica_id, owner)
                );
            """
            for statement in schema.split(";"):
                if statement.strip():
                    db.execute(statement)

    def _connect(self, write=False):
        return self.store.db(write)

    def preview_local(
        self, path: str, kind: str, name: str | None = None, linked: bool = False
    ) -> dict[str, Any]:
        if kind not in {"model", "base", "adapter", "dataset"}:
            raise ValueError("Kind must be model, adapter or dataset")
        source = Path(path).expanduser().absolute()
        inventory = manifest(source)
        metadata = (
            _adapter_metadata(source) if kind == "adapter" else {"origin": "imported"}
        )
        return {
            "path": str(source),
            "name": name or source.name,
            "kind": "model" if kind == "base" else kind,
            "linked": bool(linked),
            "manifest": inventory,
            "metadata": metadata,
        }

    def import_local(
        self,
        path: str,
        kind: str,
        name: str | None = None,
        linked: bool = False,
        expected_digest: str | None = None,
        metadata: dict | None = None,
        replica_status: str = "verified",
        source_identity: str | None = None,
    ) -> dict[str, Any]:
        if replica_status not in ("verified", "partial"):
            raise ValueError("Invalid initial replica status")
        preview = self.preview_local(path, kind, name, linked)
        if metadata:
            preview["metadata"].update(metadata)
        if expected_digest and preview["manifest"]["digest"] != expected_digest:
            raise ValueError("Source changed since preview. Create a new preview.")
        source = Path(preview["path"])
        asset_id, replica_id = uuid.uuid4().hex, uuid.uuid4().hex
        destination = source if linked else self.artifact_dir / replica_id
        created = _now()
        if not linked:
            staging = Path(tempfile.mkdtemp(prefix=".incoming-", dir=self.artifact_dir))
            try:
                if source.is_dir():
                    shutil.copytree(source, staging / "content", symlinks=True)
                else:
                    (staging / "content").mkdir()
                    shutil.copy2(
                        source, staging / "content" / source.name, follow_symlinks=False
                    )
                staged = staging / "content"
                # Copying can race source mutation. Compare exact bytes to the frozen inventory.
                copied = manifest(staged)
                if copied["digest"] != preview["manifest"]["digest"]:
                    raise ValueError(
                        "Source changed during import. Create a new preview."
                    )
                os.replace(staged, destination)
            finally:
                shutil.rmtree(staging, ignore_errors=True)
        try:
            with self._connect(True) as db:
                db.execute(
                    "INSERT INTO catalog_assets VALUES (?,?,?,?,?,?,?,?)",
                    (
                        asset_id,
                        preview["name"],
                        preview["kind"],
                        source_identity or str(source),
                        preview["manifest"]["digest"],
                        _json(preview["manifest"]),
                        _json(preview["metadata"]),
                        created,
                    ),
                )
                db.execute(
                    "INSERT INTO catalog_replicas VALUES (?,?,?,?,?,?,?)",
                    (
                        replica_id,
                        asset_id,
                        str(destination),
                        int(linked),
                        replica_status,
                        created,
                        created,
                    ),
                )
                if preview["kind"] == "adapter":
                    from .release_gate import stage

                    stage(self.store, db, "adapter", asset_id)
        except BaseException:
            if not linked:
                shutil.rmtree(destination, ignore_errors=True)
            raise
        return self.get_asset(asset_id)

    def get_asset(self, asset_id: str) -> dict[str, Any]:
        from .release_gate import hidden

        with self._connect() as db:
            db.execute("BEGIN")
            if asset_id in hidden(self.store, db, "adapter"):
                raise ValueError("Adapter is awaiting approval or was rejected")
            row = db.execute(
                "SELECT * FROM catalog_assets WHERE id=?", (asset_id,)
            ).fetchone()
            if not row:
                raise ValueError(f"Unknown asset: {asset_id}")
            return self._read_asset(db, row)

    @staticmethod
    def _read_asset(db, row):
        replicas = db.execute(
            "SELECT * FROM catalog_replicas WHERE asset_id=? ORDER BY created_at",
            (row["id"],),
        )
        asset = dict(row)
        asset["manifest"] = json.loads(asset["manifest"])
        asset["manifest_digest"] = asset["revision"]
        asset["metadata"] = json.loads(asset["metadata"])
        asset["replicas"] = [dict(replica) for replica in replicas]
        asset["replica"] = asset["replicas"][0] if replicas else None
        return asset

    def list_assets(self) -> list[dict[str, Any]]:
        from .release_gate import hidden

        with self._connect() as db:
            db.execute("BEGIN")
            private = hidden(self.store, db, "adapter")
            return [
                self._read_asset(db, row)
                for row in db.execute(
                    "SELECT * FROM catalog_assets ORDER BY created_at DESC"
                )
                if row["id"] not in private
            ]

    def verify(self, asset_id: str) -> dict[str, Any]:
        asset = self.get_asset(asset_id)
        for replica in asset["replicas"]:
            if replica["status"] in ("evicted", "partial"):
                continue
            try:
                observed = manifest(replica["path"])
                status = (
                    "verified"
                    if observed["digest"] == asset["manifest_digest"]
                    else "changed"
                )
            except (OSError, ValueError):
                status = "missing"
            with self._connect(True) as db:
                db.execute(
                    "UPDATE catalog_replicas SET status=?, verified_at=? WHERE id=?",
                    (status, _now(), replica["id"]),
                )
        return self.get_asset(asset_id)

    def resolve_verified(self, asset_id: str, expected_digest: str) -> dict[str, Any]:
        """Re-hash a replica before consumption and reject changed or unavailable inputs."""
        asset = self.get_asset(asset_id)
        if not expected_digest or asset["manifest_digest"] != expected_digest:
            raise ValueError("Pinned asset digest does not match the catalogue")
        asset = self.verify(asset_id)
        for replica in asset["replicas"]:
            if replica["status"] == "verified":
                return {"asset": asset, "replica": replica, "path": replica["path"]}
        raise ValueError("Pinned asset has no verified available replica")

    def evict(self, asset_id: str, replica_id: str | None = None) -> dict[str, Any]:
        asset = self.get_asset(asset_id)
        replicas = [
            r for r in asset["replicas"] if replica_id is None or r["id"] == replica_id
        ]
        if not replicas:
            raise ValueError(f"Unknown replica: {replica_id}")
        with self._connect(True) as db:
            # Jobs pin assets in their frozen JSON payload. Take the SQLite writer lock
            # before checking so submission cannot race this decision.
            try:
                active_jobs = db.execute(
                    "SELECT id,payload FROM jobs WHERE status IN ('queued','running','paused','blocked')"
                ).fetchall()
            except sqlite3.OperationalError:
                active_jobs = []

            def contains(value):
                if isinstance(value, dict):
                    return any(contains(v) for v in value.values())
                if isinstance(value, list):
                    return any(contains(v) for v in value)
                return value == asset_id

            if any(contains(json.loads(job["payload"])) for job in active_jobs):
                raise ValueError("Asset is referenced by an active or queued job")
            for replica in replicas:
                if db.execute(
                    "SELECT 1 FROM catalog_leases WHERE replica_id=?", (replica["id"],)
                ).fetchone():
                    raise ValueError("Replica is leased by an active job")
                if replica["status"] in ("evicted", "partial"):
                    continue
                if not replica["linked"]:
                    path = Path(replica["path"])
                    # Never delete a location outside managed artifact storage.
                    if path.parent != self.artifact_dir:
                        raise ValueError("Replica location is outside managed storage")
                    if path.is_symlink():
                        raise ValueError("Managed replica is unexpectedly a symlink")
                    if path.exists():
                        shutil.rmtree(path)
                db.execute(
                    "UPDATE catalog_replicas SET status='evicted' WHERE id=?",
                    (replica["id"],),
                )
        return self.get_asset(asset_id)


ACTIONS = {
    "catalog_preview": "read",
    "catalog_list": "read",
    "catalog_get": "read",
    "catalog_import": "run",
    "catalog_verify": "write",
    "catalog_evict": "delete",
    "catalog_bind_base": "write",
    "hub_preview": "read",
    "hub_download": "run",
    "watch_save": "write",
    "watch_toggle": "write",
    "watch_list": "read",
    "watch_scan": "run",
    "finding_list": "read",
    "finding_disposition": "write",
    "publication_preview": "read",
    "publication_submit": "publish",
}


def _permitted_path(store, path: str) -> Path:
    root = Path(store.imports).resolve()
    try:
        source = Path(path).expanduser().resolve(strict=True)
    except OSError as exc:
        raise ValueError(f"Local source unavailable: {exc}") from exc
    if not source.is_relative_to(root):
        raise ValueError(f"Local import must be within {root}")
    return source


def handle(store, action: str, p: dict) -> dict:
    catalog = Catalog(store)
    if action == "publication_preview":
        return {"preview": _publication_preview(store, p)}
    if action == "publication_submit":
        if not isinstance(p.get("preview"), dict):
            raise ValueError("A reviewed publication preview is required")
        return store.enqueue("publication_submit", {"preview": p["preview"]})
    if action == "watch_toggle":
        watch = store.get(p["id"], "watch")
        if not isinstance(p.get("enabled"), bool):
            raise ValueError("enabled must be a boolean")
        watch["enabled"] = p["enabled"]
        return {"watch": store.put("watch", watch, id=watch["id"])}
    if action == "watch_save":
        return {"watch": _watch_save(store, p)}
    if action == "watch_list":
        watches = store.list("watch")
        for watch in watches:
            watch["next_three_local"] = _watch_upcoming(watch)
        return {"watches": watches}
    if action == "finding_list":
        return {"findings": store.list("finding")}
    if action == "finding_disposition":
        finding = store.get(p["id"], "finding")
        if p.get("disposition") not in ("new", "shortlisted", "dismissed"):
            raise ValueError("Invalid disposition")
        finding["disposition"] = p["disposition"]
        return {"finding": store.put("finding", finding, id=finding["id"])}
    if action == "watch_scan":
        watch = store.get(p["id"], "watch")
        return store.enqueue("watch_scan", {"watch_id": watch["id"], "watch": watch})
    if action == "hub_preview":
        return {"preview": _hub_preview(store, p)}
    if action == "hub_download":
        preview = p.get("preview")
        if not isinstance(preview, dict):
            raise ValueError("A frozen Hub preview is required")
        return store.enqueue(
            "hub_download",
            {**preview, "high_performance": bool(p.get("high_performance"))},
        )
    if action == "catalog_bind_base":
        asset = catalog.get_asset(p["id"])
        base = catalog.get_asset(p["base_id"])
        if asset["kind"] != "adapter" or base["kind"] != "model":
            raise ValueError("Select an adapter and a model")
        metadata = asset["metadata"]
        metadata["target_base"] = base["id"]
        metadata["target_base_id"] = base["id"]
        metadata["target_base_digest"] = base["manifest_digest"]
        metadata["base_binding"] = "operator-declared, load compatibility unverified"
        with store.db(True) as db:
            db.execute(
                "UPDATE catalog_assets SET metadata=? WHERE id=?",
                (_json(metadata), asset["id"]),
            )
        return {"asset": catalog.get_asset(asset["id"])}
    if action == "catalog_list":
        return {"assets": catalog.list_assets()}
    if action == "catalog_get":
        return {"asset": catalog.get_asset(p["id"])}
    if action == "catalog_preview":
        source = _permitted_path(store, p["path"])
        return {
            "preview": catalog.preview_local(
                str(source), p["kind"], p.get("name"), p.get("linked", False)
            )
        }
    if action == "catalog_import":
        source = _permitted_path(store, p["path"])
        if not p.get("expected_digest"):
            raise ValueError(
                "Preview the source and supply expected_digest before import"
            )
        payload = {
            "path": str(source),
            "kind": p["kind"],
            "name": p.get("name"),
            "linked": bool(p.get("linked", False)),
            "expected_digest": p["expected_digest"],
        }
        return store.enqueue("catalog_import", payload)
    if action == "catalog_verify":
        return {"asset": catalog.verify(p["id"])}
    if action == "catalog_evict":
        return {"asset": catalog.evict(p["id"], p.get("replica_id"))}
    raise ValueError(f"Unknown catalogue action: {action}")


def execute(store, action: str, p: dict, job_id: str) -> dict:
    if action == "hub_download":
        return _download_hub(store, p, job_id)
    if action == "watch_scan":
        return _scan(store, p, job_id)
    if action == "publication_submit":
        return _publish(store, p, job_id)
    if action != "catalog_import":
        raise ValueError(f"Unknown catalogue job: {action}")
    source = _permitted_path(store, p["path"])
    store.progress(job_id, 0.1, "Checking the pinned source and copying files")
    asset = Catalog(store).import_local(
        str(source),
        p["kind"],
        p.get("name"),
        p.get("linked", False),
        p["expected_digest"],
    )
    store.progress(job_id, 1.0, "Imported and verified")
    return {"asset": asset}


def _hub_token(env_name):
    if not env_name:
        return False
    if (
        not isinstance(env_name, str)
        or not env_name.startswith("LF_CREDENTIAL_")
        or not env_name.replace("_", "").isalnum()
    ):
        raise ValueError("Credential must be an environment variable name")
    token = os.environ.get(env_name)
    if not token:
        raise ValueError(f"Credential environment variable {env_name} is unavailable")
    return token


def _hub_endpoint(store, endpoint):
    if not endpoint or endpoint == "https://huggingface.co":
        return "https://huggingface.co"
    approved = {item.get("url") for item in store.list("hub_endpoint")}
    if endpoint not in approved:
        raise ValueError("Hub endpoint is not in the operator-configured allowlist")
    if not endpoint.startswith("https://"):
        raise ValueError("Hub endpoint must use HTTPS")
    return endpoint


def _hub_preview(store, p):
    from huggingface_hub import HfApi

    repo_id = p.get("repo_id", "")
    repo_type = p.get("repo_type", "model")
    if repo_type not in ("model", "dataset") or not repo_id or "/" not in repo_id:
        raise ValueError("Select a model or dataset repository using owner/name")
    api = HfApi(
        endpoint=_hub_endpoint(store, p.get("endpoint")),
        token=_hub_token(p.get("token_env")),
    )
    info = api.repo_info(
        repo_id,
        repo_type=repo_type,
        revision=p.get("revision") or "main",
        files_metadata=True,
    )
    if not info.sha or len(info.sha) != 40:
        raise ValueError("Provider did not return a full pinned commit")
    files = [
        {"path": f.rfilename, "size": f.size, "blob_id": f.blob_id}
        for f in (info.siblings or [])
    ]
    if not files:
        raise ValueError("Repository has no visible files")
    selected = p.get("files") or None
    if selected:
        if not isinstance(selected, list) or any(
            x not in {f["path"] for f in files} for x in selected
        ):
            raise ValueError("Selection must contain exact visible repository paths")
        files = [f for f in files if f["path"] in selected]
    return {
        "repo_id": repo_id,
        "repo_type": repo_type,
        "revision": info.sha,
        "requested_revision": p.get("revision") or "main",
        "files": files,
        "selection_partial": bool(selected),
        "gated": bool(getattr(info, "gated", False)),
        "private": bool(getattr(info, "private", False)),
        "estimated_bytes": sum(f["size"] or 0 for f in files),
        "endpoint": p.get("endpoint"),
        "token_env": p.get("token_env"),
        "kind": p.get("kind") or ("dataset" if repo_type == "dataset" else "model"),
    }


def _download_hub(store, p, job_id):
    # This executes in a dedicated process, so per-transfer flags cannot leak to peers.
    if p.get("high_performance"):
        os.environ["HF_XET_HIGH_PERFORMANCE"] = "1"
    else:
        os.environ.pop("HF_XET_HIGH_PERFORMANCE", None)
    from huggingface_hub import constants, snapshot_download

    constants.HF_XET_HIGH_PERFORMANCE = bool(p.get("high_performance"))
    revision = p.get("revision", "")
    if len(revision) != 40 or any(
        c not in "0123456789abcdef" for c in revision.lower()
    ):
        raise ValueError("A full resolved commit is required")
    files = p.get("files")
    if not isinstance(files, list) or not files:
        raise ValueError("Frozen file inventory is required")
    allow = [f["path"] for f in files]
    if len(allow) != len(set(allow)) or any(
        not isinstance(x, str) or x.startswith("/") or ".." in Path(x).parts
        for x in allow
    ):
        raise ValueError("Invalid frozen file inventory")
    full = _hub_preview(
        store,
        {
            "repo_id": p["repo_id"],
            "repo_type": p["repo_type"],
            "revision": revision,
            "endpoint": p.get("endpoint"),
            "token_env": p.get("token_env"),
            "kind": p["kind"],
        },
    )
    visible = {entry["path"]: entry for entry in full["files"]}
    if any(
        item["path"] not in visible
        or item.get("size") != visible[item["path"]].get("size")
        or item.get("blob_id") != visible[item["path"]].get("blob_id")
        for item in files
    ):
        raise ValueError("Frozen file inventory differs from the pinned repository")
    p = dict(p, selection_partial=set(allow) != set(visible))
    store.progress(job_id, 0.05, "Downloading pinned Hub revision")
    scratch_root = Path(store.root) / "downloads"
    scratch_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="hub-", dir=scratch_root) as temporary:
        destination = Path(temporary) / "content"
        snapshot_download(
            repo_id=p["repo_id"],
            repo_type=p["repo_type"],
            revision=revision,
            local_dir=destination,
            cache_dir=Path(store.root) / "hub-cache",
            token=_hub_token(p.get("token_env")),
            endpoint=_hub_endpoint(store, p.get("endpoint")),
            allow_patterns=allow,
        )
        metadata_dir = destination / ".cache" / "huggingface"
        if metadata_dir.exists():
            shutil.rmtree(metadata_dir)
        cache_parent = destination / ".cache"
        if cache_parent.exists() and not any(cache_parent.iterdir()):
            cache_parent.rmdir()
        inventory = manifest(destination)
        actual = {entry["path"]: entry["size"] for entry in inventory["files"]}
        if set(actual) != set(allow):
            raise ValueError(
                "Download is incomplete or differs from the frozen file inventory"
            )
        for item in files:
            if item.get("size") is not None and actual[item["path"]] != item["size"]:
                raise ValueError(f"Downloaded size mismatch for {item['path']}")
        asset = Catalog(store).import_local(
            str(destination),
            p["kind"],
            name=p["repo_id"],
            expected_digest=inventory["digest"],
            metadata={
                "origin": "hub",
                "repo_id": p["repo_id"],
                "repo_type": p["repo_type"],
                "resolved_revision": revision,
                "partial_selection": bool(p.get("selection_partial")),
                "transfer_mode": "high-performance"
                if p.get("high_performance")
                else "normal",
            },
            replica_status="partial" if p.get("selection_partial") else "verified",
            source_identity=f"hub:{p['repo_type']}:{p['repo_id']}@{revision}",
        )
        store.progress(job_id, 1, "Download complete and registered")
        return {"asset": Catalog(store).get_asset(asset["id"])}


def _watch_upcoming(watch):
    from zoneinfo import ZoneInfo

    from apscheduler.triggers.cron import CronTrigger

    trigger = CronTrigger.from_crontab(
        watch["cron"], timezone=ZoneInfo(watch["timezone"])
    )
    current = datetime.now(timezone.utc)
    upcoming = [trigger.get_next_fire_time(None, current)]
    for _ in range(2):
        upcoming.append(trigger.get_next_fire_time(upcoming[-1], upcoming[-1]))
    return [
        instant.astimezone(ZoneInfo(watch["timezone"])).isoformat()
        for instant in upcoming
    ]


def _watch_save(store, p):
    from datetime import datetime
    from zoneinfo import ZoneInfo

    from apscheduler.triggers.cron import CronTrigger

    name = str(p.get("name", "")).strip()
    if not name:
        raise ValueError("A watch name is required")
    zone = p.get("timezone") or "UTC"
    try:
        trigger = CronTrigger.from_crontab(p.get("cron", ""), timezone=ZoneInfo(zone))
    except Exception as exc:
        raise ValueError(f"Invalid cron or timezone: {exc}") from exc
    kinds = p.get("kinds", ["model"])
    if not kinds or any(k not in ("model", "adapter", "dataset") for k in kinds):
        raise ValueError("Watch kinds must be model, adapter and/or dataset")
    limit = int(p.get("limit", 100))
    if not 1 <= limit <= 1000:
        raise ValueError("Watch limit must be between 1 and 1000")
    current = datetime.now(timezone.utc)
    next_time = trigger.get_next_fire_time(None, current)
    upcoming = [next_time]
    for _ in range(2):
        upcoming.append(trigger.get_next_fire_time(upcoming[-1], upcoming[-1]))
    watch = {
        "name": name,
        "cron": p["cron"],
        "timezone": zone,
        "kinds": list(dict.fromkeys(kinds)),
        "query": str(p.get("query", "")),
        "limit": limit,
        "enabled": bool(p.get("enabled", True)),
        "reviewer": p.get("reviewer"),
        "endpoint": p.get("endpoint"),
        "token_env": p.get("token_env"),
        "next_fire": next_time.timestamp(),
        "next_three_local": [
            instant.astimezone(ZoneInfo(zone)).isoformat() for instant in upcoming
        ],
        "filters": p.get("filters") or {},
        "unknown_policy": p.get("unknown_policy", "review"),
        "cursor": {},
        "last_scan": None,
        "coverage": "not scanned",
    }
    allowed_filters = {
        "authors",
        "terms",
        "exclusions",
        "tags",
        "language",
        "task",
        "architecture",
        "license",
        "format",
        "parameter_min",
        "parameter_max",
        "base_lineage",
        "novelty",
    }
    if (
        not isinstance(watch["filters"], dict)
        or set(watch["filters"]) - allowed_filters
    ):
        raise ValueError("Unsupported discovery filter fields")
    if watch["unknown_policy"] not in ("include", "exclude", "review"):
        raise ValueError("unknown_policy must be include, exclude or review")
    return store.put("watch", watch, id=p.get("id"))


def _discovery_filter(row, watch):
    filters = watch.get("filters") or {}
    repo = str(row.id).lower()
    tags = [str(t).lower() for t in (getattr(row, "tags", None) or [])]
    unknowns = []
    authors = filters.get("authors") or []
    if authors and repo.split("/")[0] not in {str(a).lower() for a in authors}:
        return False, unknowns
    if any(
        str(term).lower() in repo or any(str(term).lower() in t for t in tags)
        for term in filters.get("exclusions", [])
    ):
        return False, unknowns
    if any(
        str(term).lower() not in repo and not any(str(term).lower() in t for t in tags)
        for term in filters.get("terms", [])
    ):
        return False, unknowns
    for field, prefix in [
        ("tags", ""),
        ("language", "language:"),
        ("task", ""),
        ("architecture", ""),
        ("license", "license:"),
        ("format", ""),
    ]:
        selected = filters.get(field) or []
        if isinstance(selected, str):
            selected = [selected]
        if not selected:
            continue
        if not tags:
            unknowns.append(field)
            if watch.get("unknown_policy") == "exclude":
                return False, unknowns
            continue
        if not any((prefix + str(value).lower()) in tags for value in selected):
            return False, unknowns
    if filters.get("base_lineage"):
        wanted = filters["base_lineage"]
        wanted = [wanted] if isinstance(wanted, str) else wanted
        base_tags = [t for t in tags if t.startswith("base_model:")]
        if not base_tags:
            unknowns.append("base_lineage")
            if watch.get("unknown_policy") == "exclude":
                return False, unknowns
        elif not any(any(str(v).lower() in tag for tag in base_tags) for v in wanted):
            return False, unknowns
    if (
        filters.get("parameter_min") is not None
        or filters.get("parameter_max") is not None
    ):
        shape = getattr(row, "safetensors", None)
        total = (
            shape.get("total")
            if isinstance(shape, dict)
            else getattr(shape, "total", None)
        )
        if total is None:
            unknowns.append("parameter_count")
            if watch.get("unknown_policy") == "exclude":
                return False, unknowns
        elif (
            filters.get("parameter_min") is not None
            and total < float(filters["parameter_min"])
        ) or (
            filters.get("parameter_max") is not None
            and total > float(filters["parameter_max"])
        ):
            return False, unknowns
    return True, unknowns


def _review_finding(store, uid, profile_id, row, revision):
    metadata = {
        "repository": row.id,
        "revision": revision,
        "tags": list(getattr(row, "tags", None) or []),
    }
    try:
        from .profiles import invoke

        result = invoke(store, profile_id, "reviewer", metadata)
        response = result.get("response")
        required = (
            "relevance",
            "suggested_domain",
            "possible_base",
            "confidence",
            "evidence_references",
            "concerns",
            "recommended_disposition",
        )
        if not isinstance(response, dict) or any(
            key not in response for key in required
        ):
            raise ValueError("Reviewer response lacks required structured fields")
        if not isinstance(response["evidence_references"], list) or any(
            ref not in metadata for ref in response["evidence_references"]
        ):
            raise ValueError("Reviewer cited evidence outside supplied source facts")
        record = {
            "status": "succeeded",
            "response": response,
            "usage": result.get("usage"),
            "model": result.get("model"),
            "profile_id": result.get("profile_id"),
            "evidence": metadata,
        }
    except Exception as exc:
        record = {
            "status": "failed",
            "reason": str(exc),
            "profile_id": profile_id,
            "evidence": metadata,
        }
    record = store.put("review", dict(record, finding_id=uid))
    with store.db(True) as db:
        row = db.execute("SELECT data FROM records WHERE id=?", (uid,)).fetchone()
        finding = json.loads(row["data"])
        finding["review"] = record
        db.execute("UPDATE records SET data=? WHERE id=?", (_json(finding), uid))


def _classifications(api, row, revision, wanted):
    siblings = getattr(row, "siblings", None)
    reason = None
    if siblings is None:
        try:
            siblings = api.repo_info(
                row.id, repo_type="model", revision=revision
            ).siblings
        except Exception as exc:
            reason = f"Repository files unavailable: {exc}"
    files = [entry.rfilename for entry in (siblings or [])]
    tags = [str(t).lower() for t in (getattr(row, "tags", None) or [])]
    configs = sorted(
        name
        for name in files
        if name == "adapter_config.json" or name.endswith("/adapter_config.json")
    )
    results = []
    if "adapter" in wanted:
        for config in configs:
            subpath = str(PurePosixPath(config).parent)
            results.append(
                {
                    "asset_kind": "adapter",
                    "subpath": "" if subpath == "." else subpath,
                    "classification": "adapter",
                    "evidence": f"Found {config}",
                }
            )
        if not configs and (not files or any(t in ("peft", "lora") for t in tags)):
            results.append(
                {
                    "asset_kind": "adapter",
                    "subpath": "",
                    "classification": "ambiguous",
                    "evidence": reason
                    or "Adapter tag without an adapter configuration",
                }
            )
    if "model" in wanted:
        has_model = "config.json" in files and any(
            name.endswith((".safetensors", ".bin", ".gguf"))
            and "adapter_model" not in name
            for name in files
        )
        if has_model:
            results.append(
                {
                    "asset_kind": "model",
                    "subpath": "",
                    "classification": "model",
                    "evidence": "Model configuration and weight file",
                }
            )
        elif not configs:
            results.append(
                {
                    "asset_kind": "model",
                    "subpath": "",
                    "classification": "ambiguous",
                    "evidence": reason
                    or "Model files do not establish a loadable base",
                }
            )
    return results


def _scan(store, p, job_id):
    from huggingface_hub import HfApi

    watch = p["watch"]
    api = HfApi(
        endpoint=_hub_endpoint(store, watch.get("endpoint")),
        token=_hub_token(watch.get("token_env")),
    )
    findings, errors = [], []
    partial = False
    cursors = dict(watch.get("cursor") or {})
    kinds = ["model"] if any(k in watch["kinds"] for k in ("model", "adapter")) else []
    if "dataset" in watch["kinds"]:
        kinds.append("dataset")
    for kind in kinds:
        try:
            listing = api.list_models if kind == "model" else api.list_datasets
            offset = int(cursors.get(kind, 0))
            if offset == -1:
                continue
            rows = list(
                listing(
                    search=watch["query"] or None,
                    sort="last_modified",
                    direction=-1,
                    limit=offset + watch["limit"] + 1,
                    full=True,
                )
            )
            page = rows[offset : offset + watch["limit"]]
            has_next = len(rows) > offset + watch["limit"]
            errors_before = len(errors)
            for row in page:
                if not getattr(row, "sha", None):
                    row = api.repo_info(row.id, repo_type=kind)
                revision = row.sha
                if not revision:
                    errors.append(f"{row.id}: no resolved revision")
                    continue
                decision, unknowns = _discovery_filter(row, watch)
                if not decision:
                    continue
                classified = (
                    _classifications(api, row, revision, watch["kinds"])
                    if kind == "model"
                    else [
                        {
                            "asset_kind": "dataset",
                            "subpath": "",
                            "classification": "dataset",
                            "evidence": "Hub dataset listing",
                        }
                    ]
                )
                for item in classified:
                    prior = [
                        finding
                        for finding in store.list("finding")
                        if finding.get("repo_id") == row.id
                        and finding.get("repo_type") == kind
                        and finding.get("asset_kind") == item["asset_kind"]
                        and finding.get("subpath", "") == item["subpath"]
                    ]
                    novelty = (
                        "new_repository"
                        if not prior
                        else (
                            "known_revision"
                            if any(
                                finding.get("revision") == revision for finding in prior
                            )
                            else "changed_revision"
                        )
                    )
                    novelty_filter = (watch.get("filters") or {}).get("novelty") or []
                    if isinstance(novelty_filter, str):
                        novelty_filter = [novelty_filter]
                    if (
                        novelty_filter
                        and novelty != "known_revision"
                        and novelty not in novelty_filter
                    ):
                        continue
                    identity = [
                        "hub",
                        kind,
                        row.id,
                        revision,
                        item["subpath"],
                        item["asset_kind"],
                    ]
                    uid = hashlib.sha256(_json(identity).encode()).hexdigest()
                    with store.db(True) as db:
                        existing = db.execute(
                            "SELECT data,created FROM records WHERE id=?", (uid,)
                        ).fetchone()
                        current = (
                            json.loads(existing["data"])
                            if existing
                            else {
                                "id": uid,
                                "kind": "finding",
                                "created": datetime.now(timezone.utc).timestamp(),
                                "repo_id": row.id,
                                "repo_type": kind,
                                "revision": revision,
                                "asset_kind": item["asset_kind"],
                                "subpath": item["subpath"],
                                "novelty": novelty,
                                "disposition": "new",
                                "watches": [],
                                "classification": item["classification"],
                                "evidence": item["evidence"],
                                "unknown_fields": unknowns,
                                "review": None,
                            }
                        )
                        current["watches"] = sorted(
                            set(current["watches"]) | {p["watch_id"]}
                        )
                        db.execute(
                            "INSERT OR REPLACE INTO records VALUES (?,?,?,?)",
                            (uid, "finding", current["created"], _json(current)),
                        )
                    findings.append(uid)
                    if watch.get("reviewer"):
                        _review_finding(store, uid, watch["reviewer"], row, revision)
            if len(errors) == errors_before:
                cursors[kind] = offset + watch["limit"] if has_next else -1
            partial = partial or has_next
        except Exception as exc:
            errors.append(f"{kind}: {exc}")
    if not partial and not errors:
        cursors = {}
    scan = store.put(
        "scan",
        {
            "watch_id": p["watch_id"],
            "job_id": job_id,
            "query": watch,
            "findings": findings,
            "partial": partial or bool(errors),
            "errors": errors,
            "count": len(findings),
        },
    )
    latest = store.get(p["watch_id"], "watch")
    latest["cursor"] = cursors
    latest["last_scan"] = scan["id"]
    latest["coverage"] = "partial" if partial or errors else "complete"
    if not partial and not errors:
        latest["last_success"] = datetime.now(timezone.utc).isoformat()
    store.put("watch", latest, id=p["watch_id"])
    if errors:
        store.progress(job_id, 1, "Scan finished with errors; findings retained")
    return {"scan": scan}


def tick(store):
    """Atomically advance each watch and enqueue at most one job per due instant."""
    import time
    from zoneinfo import ZoneInfo

    from apscheduler.triggers.cron import CronTrigger

    now = time.time()
    with store.db(True) as db:
        rows = db.execute("SELECT id,data FROM records WHERE kind='watch'").fetchall()
        for row in rows:
            watch = json.loads(row["data"])
            if not watch.get("enabled") or watch.get("next_fire", now + 1) > now:
                continue
            due = watch["next_fire"]
            trigger = CronTrigger.from_crontab(
                watch["cron"], timezone=ZoneInfo(watch["timezone"])
            )
            next_fire = trigger.get_next_fire_time(
                None, datetime.fromtimestamp(now, timezone.utc)
            )
            watch["next_fire"] = next_fire.timestamp()
            db.execute(
                "UPDATE records SET data=? WHERE id=?", (_json(watch), row["id"])
            )
            active = db.execute(
                """SELECT 1 FROM jobs WHERE action='watch_scan'
                AND status IN ('queued','running','paused','blocked')
                AND json_extract(payload, '$.watch_id')=? LIMIT 1""",
                (row["id"],),
            ).fetchone()
            if active:
                continue
            uid = hashlib.sha256(f"watch:{row['id']}:{due}".encode()).hexdigest()
            payload = {"watch_id": row["id"], "watch": watch, "scheduled_fire": due}
            inserted = db.execute(
                """INSERT OR IGNORE INTO jobs
                (id,action,payload,status,created,updated,dependencies,actor,worker)
                VALUES (?,?,?,'queued',?,?,?,'scheduler','local')""",
                (uid, "watch_scan", _json(payload), now, now, "[]"),
            ).rowcount
            if inserted:
                store.event(db, uid, "Scheduled discovery scan queued")


def _publication_files(root, asset):
    permitted = {
        "adapter_config.json",
        "adapter_model.safetensors",
        "adapter_model.bin",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
        "tokenizer.model",
    }
    files = [
        dict(entry)
        for entry in asset["manifest"]["files"]
        if entry["path"] in permitted
    ]
    paths = {f["path"] for f in files}
    if "adapter_config.json" not in paths or not paths.intersection(
        {"adapter_model.safetensors", "adapter_model.bin"}
    ):
        raise ValueError("Verified adapter configuration and weights are required")
    sanitized = {}
    redactions = []
    sensitive_keys = {
        "access_token",
        "api_key",
        "auth_token",
        "credential",
        "credentials",
        "hf_token",
        "password",
        "private_key",
        "secret",
        "token",
    }

    def clean(value, location):
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                child = f"{location}.{key}"
                if key.lower() in sensitive_keys:
                    redactions.append(child)
                    result[key] = "[REDACTED]"
                else:
                    result[key] = clean(item, child)
            return result
        if isinstance(value, list):
            return [clean(item, f"{location}[{i}]") for i, item in enumerate(value)]
        if isinstance(value, str) and (
            value.startswith(("/", "~/", "file://"))
            or re.match(r"^[A-Za-z]:[\\/]", value)
        ):
            redactions.append(location)
            return "[REDACTED LOCAL PATH]"
        return value

    for entry in files:
        if entry["path"].endswith(".json"):
            try:
                data = json.loads((root / entry["path"]).read_text(encoding="utf-8"))
            except (ValueError, OSError) as exc:
                raise ValueError(
                    f"Cannot inspect {entry['path']} for private data: {exc}"
                ) from exc
            clean_data = clean(data, entry["path"])
            if clean_data != data:
                content = (_json(clean_data) + "\n").encode()
                sanitized[entry["path"]] = content
                entry["size"] = len(content)
                entry["sha256"] = hashlib.sha256(content).hexdigest()
    return files, sanitized, redactions


def _publication_preview(store, p):
    from huggingface_hub import HfApi

    asset = Catalog(store).get_asset(p["asset_id"])
    if asset["kind"] != "adapter":
        raise ValueError("Only adapter builds can be published")
    resolved = Catalog(store).resolve_verified(asset["id"], asset["manifest_digest"])
    root = Path(resolved["path"])
    files, _, redactions = _publication_files(root, asset)
    repo_id, branch = p.get("repo_id", ""), p.get("branch") or "main"
    if "/" not in repo_id:
        raise ValueError("Select an existing owner/repository destination")
    api = HfApi(
        endpoint=_hub_endpoint(store, p.get("endpoint")),
        token=_hub_token(p.get("token_env")),
    )
    info = api.repo_info(
        repo_id, repo_type="model", revision=branch, files_metadata=True
    )
    if not info.sha or len(info.sha) != 40:
        raise ValueError("Destination has no full branch head")
    visible = {f.rfilename: f for f in info.siblings or []}
    metadata = asset["metadata"]
    declared_base = metadata.get("declared_base")
    if not isinstance(declared_base, str) or not re.fullmatch(
        r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", declared_base
    ):
        declared_base = "unknown"
    card = (
        "# Adapter\n\n"
        f"Loading base: {declared_base}\n\n"
        f"Production method: {metadata.get('production_method') or 'unknown'}\n\n"
        "Lineage, training data and evaluation results require independent review.\n"
    )
    card_entry = {
        "path": "README.md",
        "size": len(card.encode()),
        "sha256": hashlib.sha256(card.encode()).hexdigest(),
    }
    candidate = files + [card_entry]
    preview = {
        "asset_id": asset["id"],
        "asset_digest": asset["manifest_digest"],
        "repo_id": repo_id,
        "branch": branch,
        "endpoint": p.get("endpoint"),
        "token_env": p.get("token_env"),
        "expected_head": info.sha,
        "visibility": "private" if getattr(info, "private", False) else "public",
        "files": candidate,
        "card": card,
        "redactions": redactions,
        "changes": [
            {
                "path": f["path"],
                "change": "update" if f["path"] in visible else "add",
                "size": f["size"],
                "sha256": f["sha256"],
            }
            for f in candidate
        ],
        "warnings": [
            "Redistribution rights and licence require review",
            "Transfer inputs, training data and private paths are excluded",
        ],
    }
    preview["digest"] = hashlib.sha256(_json(preview).encode()).hexdigest()
    return preview


def _publish(store, p, job_id):
    from huggingface_hub import CommitOperationAdd, HfApi

    preview = p["preview"]
    saved_digest = preview.get("digest")
    if (
        not saved_digest
        or hashlib.sha256(
            _json({k: v for k, v in preview.items() if k != "digest"}).encode()
        ).hexdigest()
        != saved_digest
    ):
        raise ValueError("Publication preview has changed")
    current = _publication_preview(store, preview)
    if current["digest"] != saved_digest:
        raise ValueError(
            "Destination or candidate changed. Refresh the publication preview."
        )
    resolved = Catalog(store).resolve_verified(
        preview["asset_id"], preview["asset_digest"]
    )
    root = Path(resolved["path"])
    _, sanitized, _ = _publication_files(root, resolved["asset"])
    operations = [
        CommitOperationAdd(
            path_in_repo=f["path"],
            path_or_fileobj=(
                preview["card"].encode()
                if f["path"] == "README.md"
                else sanitized[f["path"]]
                if f["path"] in sanitized
                else root / f["path"]
            ),
        )
        for f in preview["files"]
    ]
    api = HfApi(
        endpoint=_hub_endpoint(store, preview.get("endpoint")),
        token=_hub_token(preview.get("token_env")),
    )
    store.progress(
        job_id, 0.2, "Submitting the reviewed bundle against the pinned head"
    )
    marker = f"Publish adapter from LoRAFactory {saved_digest[:16]}"
    reconciled = False
    try:
        commit = api.create_commit(
            repo_id=preview["repo_id"],
            repo_type="model",
            revision=preview["branch"],
            parent_commit=preview["expected_head"],
            operations=operations,
            commit_message=marker,
        )
    except Exception as exc:
        try:
            from huggingface_hub import hf_hub_download

            commits = api.list_repo_commits(
                preview["repo_id"], repo_type="model", revision=preview["branch"]
            )
            head = commits[0]
            if head.commit_id == preview["expected_head"] or head.title != marker:
                raise ValueError(
                    "Remote head does not identify the reviewed submission"
                )
            for item in preview["files"]:
                path = hf_hub_download(
                    repo_id=preview["repo_id"],
                    repo_type="model",
                    revision=head.commit_id,
                    filename=item["path"],
                    cache_dir=Path(store.root) / "hub-cache",
                    endpoint=_hub_endpoint(store, preview.get("endpoint")),
                    token=_hub_token(preview.get("token_env")),
                )
                if _hash_file(Path(path)) != item["sha256"]:
                    raise ValueError(
                        "Remote file hash differs from the reviewed bundle"
                    )
            from types import SimpleNamespace

            commit = SimpleNamespace(
                oid=head.commit_id,
                commit_url=f"{_hub_endpoint(store, preview.get('endpoint')) or 'https://huggingface.co'}/{preview['repo_id']}/commit/{head.commit_id}",
            )
            reconciled = True
        except Exception as recovery:
            raise ValueError(
                f"Publication failed or acknowledgement was lost. Remote reconciliation was inconclusive: {recovery}"
            ) from exc
    record = store.put(
        "publication",
        {
            "asset_id": preview["asset_id"],
            "destination": preview["repo_id"],
            "branch": preview["branch"],
            "previous_head": preview["expected_head"],
            "commit": commit.oid,
            "url": commit.commit_url,
            "preview_digest": saved_digest,
            "files": preview["files"],
            "visibility": preview["visibility"],
            "reconciled": reconciled,
        },
    )
    store.progress(job_id, 1, "Publication committed")
    return {"publication": record}
