"""Attempt-scoped streaming transfers for remote worker inputs and outputs.

The coordinator authorizes catalogue revisions for each attempt. Workers can
only download these revisions and upload files under that attempt's lease.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import re
import shutil
import tempfile
import time
import uuid
from pathlib import Path, PurePosixPath
from urllib.parse import quote

from .catalog import Catalog, _json, _now, manifest

_CHUNK = 1024 * 1024
_ID = re.compile(r"^[0-9a-f]{32}$")
_HASH = re.compile(r"^[0-9a-f]{64}$")
_MAX_FILES = 100000
_MAX_BYTES = 1024**5


def _id(value):
    if not isinstance(value, str) or not _ID.fullmatch(value):
        raise ValueError("Invalid managed identifier")
    return value


def _safe_file(value):
    if not isinstance(value, str) or not value or len(value) > 4096:
        raise ValueError("Invalid manifest path")
    if "\\" in value or "\x00" in value or ":" in value:
        raise ValueError("Invalid manifest path")
    parts = value.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError("Invalid manifest path")
    path = PurePosixPath(value)
    if path.is_absolute():
        raise ValueError("Invalid manifest path")
    return path


def validate_manifest(value):
    """Validate the portable catalogue inventory and its canonical digest."""
    if not isinstance(value, dict) or not isinstance(value.get("files"), list):
        raise ValueError("Invalid transfer manifest")
    files = value["files"]
    if not files or len(files) > _MAX_FILES:
        raise ValueError("Transfer manifest has an invalid file count")
    seen = set()
    parents = set()
    total = 0
    for entry in files:
        if not isinstance(entry, dict) or set(entry) != {"path", "size", "sha256"}:
            raise ValueError("Invalid transfer entry")
        path = _safe_file(entry["path"])
        folded = str(path).casefold()
        if folded in seen:
            raise ValueError("Duplicate transfer path")
        seen.add(folded)
        parents.update(
            str(parent).casefold() for parent in path.parents if str(parent) != "."
        )
        if type(entry["size"]) is not int or entry["size"] < 0:
            raise ValueError("Invalid transfer file size")
        if not isinstance(entry["sha256"], str) or not _HASH.fullmatch(entry["sha256"]):
            raise ValueError("Invalid transfer file digest")
        total += entry["size"]
        if total > _MAX_BYTES:
            raise ValueError("Transfer exceeds the size limit")
    if seen & parents:
        raise ValueError("A transfer path is both a file and directory")
    if files != sorted(files, key=lambda item: item["path"]):
        raise ValueError("Transfer entries are not sorted")
    digest = hashlib.sha256(_json(files).encode()).hexdigest()
    if (
        value.get("digest") != digest
        or type(value.get("size")) is not int
        or value["size"] != total
    ):
        raise ValueError("Transfer manifest digest or size does not match")
    return value


def _inside(root, *parts):
    """Reject symlinks in every component of a managed path."""
    root = Path(root)
    path = root.joinpath(*map(str, parts))
    if not path.is_relative_to(root):
        raise ValueError("Transfer path escapes the workspace")
    current = root
    if current.is_symlink():
        raise ValueError("Linked transfer directories are not allowed")
    for part in path.relative_to(root).parts:
        current = current / part
        if current.is_symlink():
            raise ValueError("Linked transfer directories are not allowed")
    if not path.resolve().is_relative_to(root.resolve()):
        raise ValueError("Transfer path escapes the workspace")
    return path


def _attempt(store, identity, job_id, attempt):
    _id(job_id)
    if type(attempt) is not int or attempt < 1:
        raise ValueError("Invalid transfer attempt")
    job = store.job(job_id)
    if (
        job["worker"] != identity
        or job["attempt"] != attempt
        or job["status"] != "running"
        or not job.get("lease")
        or job["lease"] <= time.time()
        or job["action"] != "remote_execute"
    ):
        raise PermissionError("The transfer attempt is expired or not assigned")
    return job


def _asset(job, asset_id):
    _id(asset_id)
    matches = [
        x
        for x in job["payload"].get("assets", [])
        if isinstance(x, dict) and x.get("id") == asset_id
    ]
    if len(matches) != 1:
        raise PermissionError("This asset is not assigned to the attempt")
    item = matches[0]
    listing = validate_manifest(item.get("manifest"))
    if item.get("manifest_digest") != listing["digest"]:
        raise ValueError("Asset revision does not match its transfer manifest")
    if item.get("kind") not in ("model", "adapter", "dataset"):
        raise ValueError("Invalid catalogue asset kind")
    if not isinstance(item.get("metadata", {}), dict):
        raise ValueError("Invalid catalogue asset metadata")
    return item


def _uploads(store):
    with store.db(True) as db:
        db.execute("""CREATE TABLE IF NOT EXISTS worker_uploads (
            id TEXT PRIMARY KEY, job_id TEXT NOT NULL, attempt INTEGER NOT NULL,
            worker TEXT NOT NULL, inventory TEXT NOT NULL, is_file INTEGER NOT NULL,
            status TEXT NOT NULL, created REAL NOT NULL)""")


def _upload_root(store, job_id, attempt, upload_id):
    return _inside(
        store.root, "worker-transfers", _id(job_id), str(attempt), _id(upload_id)
    )


def _partial_root(store, job_id, attempt, upload_id):
    return _inside(
        store.root,
        "worker-transfers",
        _id(job_id),
        str(attempt),
        _id(upload_id) + "-partial",
    )


def _entry(root, relative):
    relative = _safe_file(relative)
    return _inside(root, *relative.parts)


def _upload(store, job, upload_id, status=None):
    import json

    _id(upload_id)
    _uploads(store)
    with store.db() as db:
        row = db.execute(
            "SELECT * FROM worker_uploads WHERE id=?", (upload_id,)
        ).fetchone()
    if (
        not row
        or row["job_id"] != job["id"]
        or row["attempt"] != job["attempt"]
        or row["worker"] != job["worker"]
    ):
        raise PermissionError("Upload is not assigned to the attempt")
    item = dict(row)
    item["inventory"] = validate_manifest(json.loads(item["inventory"]))
    if status and item["status"] != status:
        raise ValueError("Upload is not in the expected state")
    return item


def attach(app, store, authenticate):
    """Register worker-authenticated file routes on the coordinator.

    authenticate(identity, request) must raise on failure. It may return None.
    """
    from fastapi import HTTPException, Request
    from fastapi.responses import FileResponse

    # FastAPI resolves postponed annotations using module globals.
    globals()["Request"] = Request
    locks = {}

    def check(identity, request, job_id, attempt):
        authenticate(identity, request)
        try:
            return _attempt(store, identity, job_id, attempt)
        except (ValueError, PermissionError, KeyError) as exc:
            raise HTTPException(403, str(exc)) from exc

    @app.get("/worker/{identity}/files/{job_id}/{attempt}/assets/{asset_id}/{index}")
    def read_asset(
        identity: str,
        job_id: str,
        attempt: int,
        asset_id: str,
        index: int,
        request: Request,
    ):
        job = check(identity, request, job_id, attempt)
        try:
            assigned = _asset(job, asset_id)
            entry = assigned["manifest"]["files"][index] if index >= 0 else None
            if entry is None:
                raise ValueError("Invalid transfer file index")
            asset = Catalog(store).get_asset(asset_id)
            if (
                asset["manifest_digest"] != assigned["manifest_digest"]
                or asset["manifest"] != assigned["manifest"]
                or asset["kind"] != assigned["kind"]
                or asset["metadata"] != (assigned.get("metadata") or {})
            ):
                raise ValueError("Catalogue manifest changed")
            replica = next(
                (
                    r
                    for r in asset["replicas"]
                    if r["status"] == "verified"
                    and (
                        not assigned.get("replica_id")
                        or r["id"] == assigned["replica_id"]
                    )
                ),
                None,
            )
            if replica is None:
                raise ValueError("The assigned replica is unavailable")
            source = Path(replica["path"])
            if source.is_symlink():
                raise ValueError("The assigned replica is unexpectedly linked")
            path = _entry(source, entry["path"]) if source.is_dir() else source
            if source.is_file() and source.name != entry["path"]:
                raise ValueError("Catalogue file does not match the manifest")
            if not path.is_file() or path.is_symlink():
                raise ValueError("Catalogue file is unavailable")
            return FileResponse(path, media_type="application/octet-stream")
        except (IndexError, ValueError, PermissionError, OSError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/worker/{identity}/files/{job_id}/{attempt}/uploads")
    async def begin_upload(identity: str, job_id: str, attempt: int, request: Request):
        job = check(identity, request, job_id, attempt)
        try:
            body = await request.json()
            listing = validate_manifest(body["manifest"])
            is_file = body.get("is_file", False)
            if type(is_file) is not bool or (is_file and len(listing["files"]) != 1):
                raise ValueError("Invalid uploaded root type")
            upload_id = _id(body.get("upload_id") or uuid.uuid4().hex)
            root = _upload_root(store, job_id, attempt, upload_id)
            _uploads(store)
            with store.db(True) as db:
                old = db.execute(
                    "SELECT * FROM worker_uploads WHERE id=?", (upload_id,)
                ).fetchone()
                if old and (
                    old["job_id"] != job_id
                    or old["attempt"] != attempt
                    or old["worker"] != identity
                    or old["inventory"] != _json(listing)
                    or old["is_file"] != int(is_file)
                ):
                    raise ValueError("Upload identifier is already in use")
                if not old:
                    db.execute(
                        "INSERT INTO worker_uploads VALUES (?,?,?,?,?,?,?,?)",
                        (
                            upload_id,
                            job["id"],
                            job["attempt"],
                            identity,
                            _json(listing),
                            int(is_file),
                            "receiving",
                            time.time(),
                        ),
                    )
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            _partial_root(store, job_id, attempt, upload_id).mkdir(
                mode=0o700, parents=True, exist_ok=True
            )
            return {
                "upload_id": upload_id,
                "status": old["status"] if old else "receiving",
            }
        except (ValueError, KeyError, OSError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/worker/{identity}/files/{job_id}/{attempt}/uploads/{upload_id}")
    def upload_status(
        identity: str, job_id: str, attempt: int, upload_id: str, request: Request
    ):
        job = check(identity, request, job_id, attempt)
        try:
            upload = _upload(store, job, upload_id)
            root = _upload_root(store, job_id, attempt, upload_id)
            partial = _partial_root(store, job_id, attempt, upload_id)
            files = []
            for index, entry in enumerate(upload["inventory"]["files"]):
                path = _entry(root, entry["path"])
                part = _inside(partial, str(index))
                if path.is_file():
                    files.append({"offset": entry["size"], "complete": True})
                elif part.is_file():
                    files.append({"offset": part.stat().st_size, "complete": False})
                else:
                    files.append({"offset": 0, "complete": False})
            return {"upload_id": upload_id, "status": upload["status"], "files": files}
        except (ValueError, PermissionError, OSError) as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.put("/worker/{identity}/files/{job_id}/{attempt}/uploads/{upload_id}/{index}")
    async def receive_file(
        identity: str,
        job_id: str,
        attempt: int,
        upload_id: str,
        index: int,
        request: Request,
        offset: int = 0,
    ):
        job = check(identity, request, job_id, attempt)
        temporary = None
        try:
            async with locks.setdefault(upload_id, asyncio.Lock()):
                upload = _upload(store, job, upload_id, "receiving")
                entry = upload["inventory"]["files"][index] if index >= 0 else None
                if entry is None:
                    raise ValueError("Invalid transfer file index")
                root = _upload_root(store, job_id, attempt, upload_id)
                path = _entry(root, entry["path"])
                path.parent.mkdir(parents=True, exist_ok=True)
                _entry(root, entry["path"])
                if path.exists():
                    raise ValueError("The transfer file was already received")
                partial = _partial_root(store, job_id, attempt, upload_id)
                part = _inside(partial, str(index))
                current = part.stat().st_size if part.exists() else 0
                if offset != current or offset < 0 or offset > entry["size"]:
                    raise ValueError(
                        "Upload offset changed; refresh the transfer status"
                    )
                temporary = _inside(partial, ".part-" + uuid.uuid4().hex)
                size = 0
                with temporary.open("xb") as out:
                    async for chunk in request.stream():
                        size += len(chunk)
                        if size > _CHUNK or current + size > entry["size"]:
                            raise ValueError("Transfer chunk exceeds the allowed size")
                        out.write(chunk)
                if size == 0 and current < entry["size"]:
                    raise ValueError("Transfer chunk is empty")
                _attempt(store, identity, job_id, attempt)
                with part.open("ab") as destination, temporary.open("rb") as source:
                    shutil.copyfileobj(source, destination, _CHUNK)
                temporary.unlink()
                temporary = None
                complete = current + size == entry["size"]
                if complete:
                    checksum = hashlib.sha256()
                    with part.open("rb") as source:
                        for block in iter(lambda: source.read(_CHUNK), b""):
                            checksum.update(block)
                    if checksum.hexdigest() != entry["sha256"]:
                        part.unlink()
                        raise ValueError("Transferred file failed its SHA-256 check")
                    os.rename(part, path)
                return {
                    "received": index,
                    "offset": current + size,
                    "complete": complete,
                }
        except (IndexError, ValueError, PermissionError, OSError) as exc:
            raise HTTPException(400, str(exc)) from exc
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    @app.post("/worker/{identity}/files/{job_id}/{attempt}/uploads/{upload_id}/finish")
    def finish_upload(
        identity: str, job_id: str, attempt: int, upload_id: str, request: Request
    ):
        job = check(identity, request, job_id, attempt)
        try:
            upload = _upload(store, job, upload_id, "receiving")
            root = _upload_root(store, job_id, attempt, upload_id)
            if manifest(root) != upload["inventory"]:
                raise ValueError("Uploaded content does not match its manifest")
            with store.db(True) as db:
                if not db.execute(
                    "UPDATE worker_uploads SET status='ready' WHERE id=? AND status='receiving'",
                    (upload_id,),
                ).rowcount:
                    raise ValueError("Upload is no longer receiving")
            return {
                "upload_id": upload_id,
                "manifest": upload["inventory"],
                "is_file": bool(upload["is_file"]),
            }
        except (ValueError, PermissionError, OSError) as exc:
            raise HTTPException(400, str(exc)) from exc


def _path(identity, job):
    return f"/worker/{quote(identity, safe='')}/files/{_id(job['id'])}/{int(job['attempt'])}"


def _response(response):
    response.raise_for_status()
    return response.json()


def _fetch(client, url, dest, expected):
    offset = dest.stat().st_size if dest.exists() else 0
    if offset > expected["size"]:
        raise ValueError("Partial download exceeds its manifest size")
    checksum = hashlib.sha256()
    if offset:
        with dest.open("rb") as old:
            for block in iter(lambda: old.read(_CHUNK), b""):
                checksum.update(block)
    if offset == expected["size"] and offset:
        if checksum.hexdigest() == expected["sha256"]:
            return
        dest.unlink()
        raise ValueError("Partial download failed its SHA-256 check")
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    with client.stream("GET", url, headers=headers) as response:
        response.raise_for_status()
        if offset and response.status_code == 200:
            offset, checksum = 0, hashlib.sha256()
        elif offset and (
            response.status_code != 206
            or not response.headers.get("content-range", "").startswith(
                f"bytes {offset}-"
            )
        ):
            raise ValueError("Server did not honor the requested transfer offset")
        size = offset
        with dest.open("ab" if offset else "wb") as output:
            for block in response.iter_bytes(chunk_size=_CHUNK):
                size += len(block)
                if size > expected["size"]:
                    raise ValueError("Download exceeds the manifest size")
                checksum.update(block)
                output.write(block)
        if size != expected["size"] or checksum.hexdigest() != expected["sha256"]:
            dest.unlink(missing_ok=True)
            raise ValueError("Downloaded file failed its SHA-256 check")


def _registered(catalog, item):
    try:
        existing = catalog.get_asset(item["id"])
    except ValueError:
        return None
    if (
        existing["manifest_digest"] != item["manifest_digest"]
        or existing["kind"] != item["kind"]
        or existing["metadata"] != (item.get("metadata") or {})
    ):
        raise ValueError(
            "Worker catalogue already contains a different asset with this ID"
        )
    try:
        return catalog.resolve_verified(item["id"], item["manifest_digest"])
    except ValueError:
        return None


def register_asset(store, descriptor, path):
    """Register a verified transferred directory using the original asset ID."""
    _id(descriptor.get("id"))
    inventory = validate_manifest(descriptor.get("manifest"))
    if descriptor.get("manifest_digest") != inventory["digest"]:
        raise ValueError("Asset revision does not match its transfer manifest")
    if descriptor.get("kind") not in ("model", "adapter", "dataset"):
        raise ValueError("Invalid catalogue asset kind")
    if not isinstance(descriptor.get("metadata", {}), dict):
        raise ValueError("Invalid catalogue asset metadata")
    catalog = Catalog(store)
    source = Path(path).absolute()
    if not source.is_relative_to(store.root) or source == store.root:
        raise ValueError("Transferred asset must be inside the workspace")
    _inside(store.root, *source.relative_to(store.root).parts)
    if not source.is_dir() or manifest(source) != inventory:
        raise ValueError("Transferred asset failed verification")
    if existing := _registered(catalog, descriptor):
        if existing["asset"]["metadata"] != (descriptor.get("metadata") or {}):
            raise ValueError("Worker asset metadata changed")
        return existing["asset"]
    replica_id = uuid.uuid4().hex
    destination = _inside(catalog.artifact_dir, replica_id)
    shutil.copytree(source, destination, symlinks=False)
    try:
        if manifest(destination) != inventory:
            raise ValueError("Transferred asset changed while copying")
        created = _now()
        with store.db(True) as db:
            old = db.execute(
                "SELECT revision,kind,metadata FROM catalog_assets WHERE id=?",
                (descriptor["id"],),
            ).fetchone()
            metadata = _json(descriptor.get("metadata") or {})
            if old and (
                old["revision"] != inventory["digest"]
                or old["kind"] != descriptor["kind"]
                or old["metadata"] != metadata
            ):
                raise ValueError("Worker asset identity or metadata changed")
            if not old:
                db.execute(
                    "INSERT INTO catalog_assets VALUES (?,?,?,?,?,?,?,?)",
                    (
                        descriptor["id"],
                        descriptor.get("name") or descriptor["id"],
                        descriptor["kind"],
                        "remote:" + descriptor["id"],
                        inventory["digest"],
                        _json(inventory),
                        metadata,
                        created,
                    ),
                )
            db.execute(
                "INSERT INTO catalog_replicas VALUES (?,?,?,?,?,?,?)",
                (
                    replica_id,
                    descriptor["id"],
                    str(destination),
                    0,
                    "verified",
                    created,
                    created,
                ),
            )
    except BaseException:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    return catalog.get_asset(descriptor["id"])


def download_assets(client, identity, job, worker_store):
    """Fetch assigned assets and register their original IDs in the worker catalogue."""
    catalog = Catalog(worker_store)
    result = {}
    for item in job["payload"].get("assets", []):
        item = _asset(job, item["id"])
        if existing := _registered(catalog, item):
            result[item["id"]] = existing["path"]
            continue
        cache_root = _inside(worker_store.root, "worker-cache")
        cache_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        cache = _inside(cache_root, item["manifest_digest"])
        usable = False
        if cache.is_dir():
            try:
                usable = manifest(cache) == item["manifest"]
            except (ValueError, OSError):
                pass
        if cache.exists() and not usable:
            raise ValueError(
                "Cached asset failed verification. Remove the damaged cache before retrying."
            )
        if not usable:
            staging = _inside(cache_root, ".partial-" + item["manifest_digest"])
            staging.mkdir(mode=0o700, exist_ok=True)
            for i, entry in enumerate(item["manifest"]["files"]):
                target = _entry(staging, entry["path"])
                target.parent.mkdir(parents=True, exist_ok=True)
                _fetch(
                    client,
                    f"{_path(identity, job)}/assets/{item['id']}/{i}",
                    target,
                    entry,
                )
            if manifest(staging) != item["manifest"]:
                raise ValueError("Downloaded asset does not match its manifest")
            try:
                staging.rename(cache)
            except FileExistsError:
                if manifest(cache) != item["manifest"]:
                    raise ValueError("Concurrent cache content does not match")
        registered = register_asset(worker_store, item, cache)
        result[item["id"]] = catalog.resolve_verified(
            registered["id"], item["manifest_digest"]
        )["path"]
    return result


def upload_tree(client, identity, job, path):
    """Stream a file or tree; repeated calls resume the same live attempt."""
    path = Path(path).absolute()
    inventory = validate_manifest(manifest(path))
    is_file = path.is_file()
    upload_id = hashlib.sha256(
        _json(
            [identity, job["id"], job["attempt"], inventory["digest"], is_file]
        ).encode()
    ).hexdigest()[:32]
    response = _response(
        client.post(
            f"{_path(identity, job)}/uploads",
            json={"manifest": inventory, "is_file": is_file, "upload_id": upload_id},
        )
    )
    if _id(response["upload_id"]) != upload_id:
        raise ValueError("Server returned a different upload identity")
    if response["status"] == "ready":
        return {"upload_id": upload_id, "manifest": inventory, "is_file": is_file}
    status = _response(client.get(f"{_path(identity, job)}/uploads/{upload_id}"))
    if status["status"] != "receiving" or len(status["files"]) != len(
        inventory["files"]
    ):
        raise ValueError("Server returned an invalid upload status")
    for i, entry in enumerate(inventory["files"]):
        offset = status["files"][i]["offset"]
        if type(offset) is not int or not 0 <= offset <= entry["size"]:
            raise ValueError("Server returned an invalid upload offset")
        if status["files"][i]["complete"]:
            continue
        source = _entry(path, entry["path"]) if path.is_dir() else path
        with source.open("rb") as data:
            data.seek(offset)
            while offset < entry["size"] or (entry["size"] == 0 and offset == 0):
                block = data.read(min(_CHUNK, entry["size"] - offset))
                response = _response(
                    client.put(
                        f"{_path(identity, job)}/uploads/{upload_id}/{i}",
                        params={"offset": offset},
                        content=block,
                        headers={"Content-Type": "application/octet-stream"},
                    )
                )
                if response.get("offset") != offset + len(block):
                    raise ValueError("Server acknowledged a different upload offset")
                offset += len(block)
                if response.get("complete"):
                    if offset != entry["size"]:
                        raise ValueError("Server completed the file early")
                    break
                if not block:
                    raise ValueError("Output file changed while uploading")
    return _response(client.post(f"{_path(identity, job)}/uploads/{upload_id}/finish"))


def materialize(store, job, pointer, destination):
    """Verify and copy a completed upload into a new coordinator workspace path."""
    active = _attempt(store, job["worker"], job["id"], job["attempt"])
    if not isinstance(pointer, dict):
        raise ValueError("Invalid upload reference")
    upload = _upload(store, active, pointer.get("upload_id"), "ready")
    if pointer.get("manifest") != upload["inventory"] or pointer.get("is_file") != bool(
        upload["is_file"]
    ):
        raise ValueError("Upload reference does not match the recorded manifest")
    src = _upload_root(store, job["id"], job["attempt"], upload["id"])
    if manifest(src) != upload["inventory"]:
        raise ValueError("Uploaded content changed before materialization")
    destination = Path(destination).absolute()
    if not destination.is_relative_to(store.root) or destination == store.root:
        raise ValueError("Output destination must be inside the coordinator workspace")
    _inside(store.root, *destination.relative_to(store.root).parts)
    destination.parent.mkdir(parents=True, exist_ok=True)
    _inside(store.root, *destination.relative_to(store.root).parts)
    if destination.exists():
        raise ValueError("Output destination already exists")
    staging = Path(tempfile.mkdtemp(prefix=".incoming-worker-", dir=destination.parent))
    try:
        copied = staging / "content"
        shutil.copytree(src, copied, symlinks=False)
        if manifest(copied) != upload["inventory"]:
            raise ValueError("Output copy failed verification")
        _attempt(store, job["worker"], job["id"], job["attempt"])
        if destination.exists():
            raise ValueError("Output destination already exists")
        os.rename(copied, destination)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return destination


def discard_attempt(store, job_id, attempt):
    """Remove completed or superseded transfer staging, retaining catalogued assets."""
    _id(job_id)
    if type(attempt) is not int or attempt < 1:
        raise ValueError("Invalid transfer attempt")
    job = store.job(job_id)
    if (
        job["attempt"] == attempt
        and job["status"] == "running"
        and (job.get("lease") or 0) > time.time()
    ):
        raise ValueError("Cannot discard the active transfer attempt")
    path = _inside(store.root, "worker-transfers", job_id, str(attempt))
    if path.exists():
        shutil.rmtree(path)
    _uploads(store)
    with store.db(True) as db:
        db.execute(
            "DELETE FROM worker_uploads WHERE job_id=? AND attempt=?", (job_id, attempt)
        )


def stage_asset(store, descriptor, path):
    """Prepare an in-place asset registration for a caller-owned transaction.

    The caller invokes the returned function with its active SQLite connection.
    This lets job completion and catalogue registration share one transaction.
    """
    _id(descriptor.get("id"))
    import json

    inventory = json.loads(_json(validate_manifest(descriptor.get("manifest"))))
    if descriptor.get("manifest_digest") != inventory["digest"]:
        raise ValueError("Asset revision does not match its transfer manifest")
    if descriptor.get("kind") not in ("model", "adapter", "dataset"):
        raise ValueError("Invalid catalogue asset kind")
    metadata = descriptor.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise ValueError("Invalid asset metadata")
    name = descriptor.get("name") or descriptor["id"]
    if not isinstance(name, str) or not name or len(name) > 1000:
        raise ValueError("Invalid asset name")
    catalog = Catalog(store)
    source = Path(path).absolute()
    if source.parent != catalog.artifact_dir or not _ID.fullmatch(source.name):
        raise ValueError("Staged asset must be a managed artifact directory")
    _inside(store.root, *source.relative_to(store.root).parts)
    if not source.is_dir() or manifest(source) != inventory:
        raise ValueError("Staged asset failed manifest verification")
    created = _now()
    metadata_json = _json(metadata)
    inventory_json = _json(inventory)
    asset_id = descriptor["id"]
    kind = descriptor["kind"]
    replica_id = source.name

    def commit(db):
        _inside(store.root, *source.relative_to(store.root).parts)
        if not source.is_dir() or manifest(source) != inventory:
            raise ValueError("Staged asset changed before commit")
        if db.execute(
            "SELECT 1 FROM catalog_assets WHERE id=?", (asset_id,)
        ).fetchone():
            raise ValueError("Asset ID is already registered")
        if db.execute(
            "SELECT 1 FROM catalog_replicas WHERE id=? OR path=?",
            (replica_id, str(source)),
        ).fetchone():
            raise ValueError("Artifact replica is already registered")
        db.execute(
            "INSERT INTO catalog_assets VALUES (?,?,?,?,?,?,?,?)",
            (
                asset_id,
                name,
                kind,
                "remote:" + asset_id,
                inventory["digest"],
                inventory_json,
                metadata_json,
                created,
            ),
        )
        db.execute(
            "INSERT INTO catalog_replicas VALUES (?,?,?,?,?,?,?)",
            (replica_id, asset_id, str(source), 0, "verified", created, created),
        )
        return asset_id

    return commit
