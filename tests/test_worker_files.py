"""Attempt-scoped artifact transfer across independent catalogue stores."""

import hashlib
import time
import uuid
from pathlib import Path

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from lorafactory import worker_files
from lorafactory.catalog import Catalog, manifest
from lorafactory.runner import claim
from lorafactory.store import Store


@pytest.fixture
def connection(tmp_path):
    server = Store(tmp_path / "central")
    worker = Store(tmp_path / "worker")
    source = tmp_path / "source"
    source.mkdir()
    (source / "config.json").write_text('{"test": true}')
    (source / "weights.bin").write_bytes(bytes(range(256)) * 20000)
    asset = Catalog(server).import_local(str(source), "model")
    desc = {
        k: asset[k]
        for k in ("id", "name", "kind", "manifest", "manifest_digest", "metadata")
    }
    job = server.enqueue(
        "remote_execute", {"worker_id": "worker-one", "assets": [desc]}
    )
    job = claim(server, "worker-one", allowed={"remote_execute"})
    app = FastAPI()

    def authenticate(identity, request):
        if (
            identity != "worker-one"
            or request.headers.get("authorization") != "Bearer secret"
        ):
            raise HTTPException(403, "invalid credential")

    worker_files.attach(app, server, authenticate)
    with TestClient(app, headers={"Authorization": "Bearer secret"}) as client:
        yield server, worker, job, desc, client


def test_assigned_asset_download_registration_and_hash_cache(connection):
    server, worker, job, desc, client = connection
    paths = worker_files.download_assets(client, "worker-one", job, worker)
    assert manifest(paths[desc["id"]]) == desc["manifest"]
    result = Catalog(worker).get_asset(desc["id"])
    assert result["kind"] == desc["kind"] and result["metadata"] == desc["metadata"]
    assert (
        Catalog(worker).resolve_verified(desc["id"], desc["manifest_digest"])["path"]
        == paths[desc["id"]]
    )
    client.headers["Authorization"] = "Bearer wrong"
    assert worker_files.download_assets(client, "worker-one", job, worker) == paths


def test_input_is_authorized_and_fenced(connection):
    server, _, job, desc, client = connection
    root = f"/worker/worker-one/files/{job['id']}/{job['attempt']}"
    assert client.get(root + f"/assets/{desc['id']}/0").status_code == 200
    assert client.get(root + f"/assets/{uuid.uuid4().hex}/0").status_code == 400
    assert client.get(root + f"/assets/{desc['id']}/99").status_code == 400
    assert (
        client.get(
            root.replace("worker-one", "other") + f"/assets/{desc['id']}/0"
        ).status_code
        == 403
    )
    with server.db(True) as db:
        db.execute("UPDATE jobs SET lease=? WHERE id=?", (time.time() - 1, job["id"]))
    assert client.get(root + f"/assets/{desc['id']}/0").status_code == 403


def test_resumes_partial_download_and_checks_revision(connection):
    _, worker, job, desc, client = connection
    root = worker.root / "worker-cache" / (".partial-" + desc["manifest_digest"])
    root.mkdir(parents=True)
    entry = next(f for f in desc["manifest"]["files"] if f["path"] == "weights.bin")
    partial = root / entry["path"]
    partial.write_bytes((bytes(range(256)) * 10000))
    assert partial.stat().st_size < entry["size"]
    paths = worker_files.download_assets(client, "worker-one", job, worker)
    assert manifest(paths[desc["id"]]) == desc["manifest"]
    assert not root.exists()


def test_download_rejects_tampered_content(connection):
    server, worker, job, desc, client = connection
    source = Catalog(server).get_asset(desc["id"])["replica"]["path"]
    (Path(source) / "weights.bin").write_bytes(b"changed")
    with pytest.raises(ValueError, match="SHA-256"):
        worker_files.download_assets(client, "worker-one", job, worker)
    with pytest.raises(ValueError, match="Unknown asset"):
        Catalog(worker).get_asset(desc["id"])


def test_output_upload_is_verified_and_attempt_scoped(connection, tmp_path):
    server, _, job, _, client = connection
    source = tmp_path / "output"
    source.mkdir()
    (source / "adapter_config.json").write_text("{}")
    (source / "adapter_model.safetensors").write_bytes(b"test weights" * 10000)
    pointer = worker_files.upload_tree(client, "worker-one", job, source)
    assert pointer["manifest"] == manifest(source)
    destination = server.root / "artifacts" / uuid.uuid4().hex
    copied = worker_files.materialize(server, job, pointer, destination)
    assert copied == destination and manifest(copied) == manifest(source)
    descriptor = dict(
        id=uuid.uuid4().hex,
        name="adapter",
        kind="adapter",
        manifest=pointer["manifest"],
        manifest_digest=pointer["manifest"]["digest"],
        metadata={"target_base_id": "base"},
    )
    registered = worker_files.register_asset(server, descriptor, copied)
    assert registered["id"] == descriptor["id"]
    assert Catalog(server).resolve_verified(
        descriptor["id"], descriptor["manifest_digest"]
    )["path"] != str(source)
    with pytest.raises(ValueError, match="already exists"):
        worker_files.materialize(server, job, pointer, destination)
    with pytest.raises(ValueError, match="workspace"):
        worker_files.materialize(server, job, pointer, tmp_path / "elsewhere")
    with server.db(True) as db:
        db.execute("UPDATE jobs SET attempt=attempt+1 WHERE id=?", (job["id"],))
    with pytest.raises(PermissionError, match="expired"):
        worker_files.materialize(
            server, job, pointer, server.root / "artifacts" / uuid.uuid4().hex
        )


def test_reject_bad_manifest_and_tampered_uploaded_bytes(connection, tmp_path):
    server, _, job, _, client = connection
    source = tmp_path / "result"
    source.mkdir()
    (source / "delta").write_bytes(b"123")
    inventory = manifest(source)
    prefix = f"/worker/worker-one/files/{job['id']}/{job['attempt']}"
    for bad_path in ("../other", "/absolute", "a/../../x", "C:/file", "dir\\file"):
        entry = {
            "path": bad_path,
            "size": 3,
            "sha256": hashlib.sha256(b"123").hexdigest(),
        }
        body = {
            "files": [entry],
            "digest": hashlib.sha256(worker_files._json([entry]).encode()).hexdigest(),
            "size": 3,
        }
        assert (
            client.post(prefix + "/uploads", json={"manifest": body}).status_code == 400
        )
    upload = client.post(prefix + "/uploads", json={"manifest": inventory}).json()[
        "upload_id"
    ]
    assert (
        client.put(prefix + f"/uploads/{upload}/0", content=b"bad").status_code == 400
    )
    assert client.post(prefix + f"/uploads/{upload}/finish").status_code == 400
    assert (
        client.put(prefix + f"/uploads/{upload}/0", content=b"123").status_code == 200
    )
    pointer = client.post(prefix + f"/uploads/{upload}/finish").json()
    root = worker_files._upload_root(server, job["id"], job["attempt"], upload)
    (root / "delta").write_bytes(b"456")
    with pytest.raises(ValueError, match="changed"):
        worker_files.materialize(
            server, job, pointer, server.root / "artifacts" / uuid.uuid4().hex
        )


def test_output_resumes_after_a_lost_connection(connection, tmp_path):
    server, _, job, _, client = connection
    source = tmp_path / "large-output"
    source.mkdir()
    (source / "large.bin").write_bytes(b"A" * (2 * worker_files._CHUNK + 7))
    offsets = []

    class DroppedConnection:
        def __getattr__(self, name):
            return getattr(client, name)

        def put(self, url, **kwargs):
            offset = kwargs["params"]["offset"]
            offsets.append(offset)
            if offset == worker_files._CHUNK:
                raise OSError("connection dropped")
            return client.put(url, **kwargs)

    with pytest.raises(OSError, match="dropped"):
        worker_files.upload_tree(DroppedConnection(), "worker-one", job, source)
    assert offsets == [0, worker_files._CHUNK]

    class TrackResume:
        def __getattr__(self, name):
            return getattr(client, name)

        def put(self, url, **kwargs):
            offsets.append(kwargs["params"]["offset"])
            return client.put(url, **kwargs)

    pointer = worker_files.upload_tree(TrackResume(), "worker-one", job, source)
    assert offsets[2:] == [worker_files._CHUNK, 2 * worker_files._CHUNK]
    assert worker_files.upload_tree(client, "worker-one", job, source) == pointer
    dest = server.root / "artifacts" / uuid.uuid4().hex
    assert manifest(worker_files.materialize(server, job, pointer, dest)) == manifest(
        source
    )


def test_pin_requested_replica_and_reject_out_of_scope_file(connection):
    server, worker, job, desc, client = connection
    source = Catalog(server).get_asset(desc["id"])
    replica_id = source["replica"]["id"]
    desc["replica_id"] = uuid.uuid4().hex
    with server.db(True) as db:
        import json

        payload = dict(job["payload"], assets=[desc])
        db.execute(
            "UPDATE jobs SET payload=? WHERE id=?", (json.dumps(payload), job["id"])
        )
    root = f"/worker/worker-one/files/{job['id']}/{job['attempt']}"
    assert client.get(root + f"/assets/{desc['id']}/0").status_code == 400
    desc["replica_id"] = replica_id
    with server.db(True) as db:
        payload = dict(job["payload"], assets=[desc])
        db.execute(
            "UPDATE jobs SET payload=? WHERE id=?", (json.dumps(payload), job["id"])
        )
    assert client.get(root + f"/assets/{desc['id']}/0").status_code == 200


def test_empty_file_round_trip(connection, tmp_path):
    server, _, job, _, client = connection
    source = tmp_path / "empty"
    source.mkdir()
    (source / "empty.bin").touch()
    pointer = worker_files.upload_tree(client, "worker-one", job, source)
    dest = server.root / "artifacts" / uuid.uuid4().hex
    assert manifest(worker_files.materialize(server, job, pointer, dest)) == manifest(
        source
    )


def test_cleanup_refuses_live_attempt_and_preserves_materialized_data(
    connection, tmp_path
):
    server, _, job, _, client = connection
    source = tmp_path / "tree"
    source.mkdir()
    (source / "data").write_bytes(b"result")
    pointer = worker_files.upload_tree(client, "worker-one", job, source)
    destination = server.root / "artifacts" / uuid.uuid4().hex
    worker_files.materialize(server, job, pointer, destination)
    with pytest.raises(ValueError, match="active"):
        worker_files.discard_attempt(server, job["id"], job["attempt"])
    with server.db(True) as db:
        db.execute("UPDATE jobs SET status='succeeded' WHERE id=?", (job["id"],))
    worker_files.discard_attempt(server, job["id"], job["attempt"])
    assert not (
        server.root / "worker-transfers" / job["id"] / str(job["attempt"])
    ).exists()
    assert (destination / "data").read_bytes() == b"result"


def test_stage_asset_registration_is_atomic_and_in_place(connection, tmp_path):
    server, _, job, _, client = connection
    source = tmp_path / "training-output"
    source.mkdir()
    (source / "adapter_model.safetensors").write_bytes(b"adapter")
    (source / "adapter_config.json").write_text("{}")
    pointer = worker_files.upload_tree(client, "worker-one", job, source)
    destination = server.root / "artifacts" / uuid.uuid4().hex
    worker_files.materialize(server, job, pointer, destination)
    asset_id = uuid.uuid4().hex
    descriptor = dict(
        id=asset_id,
        name="result",
        kind="adapter",
        manifest=pointer["manifest"],
        manifest_digest=pointer["manifest"]["digest"],
        metadata={"target_base_id": "base"},
    )
    stage = worker_files.stage_asset(server, descriptor, destination)
    with pytest.raises(ValueError, match="Unknown asset"):
        Catalog(server).get_asset(asset_id)
    with pytest.raises(RuntimeError, match="rollback"):
        with server.db(True) as db:
            assert stage(db) == asset_id
            raise RuntimeError("rollback")
    with pytest.raises(ValueError, match="Unknown asset"):
        Catalog(server).get_asset(asset_id)
    with server.db(True) as db:
        stage(db)
    result = Catalog(server).get_asset(asset_id)
    assert result["replica"]["path"] == str(destination)
    assert result["replica"]["id"] == destination.name
    assert result["metadata"] == descriptor["metadata"]
    with pytest.raises(ValueError, match="already registered"):
        with server.db(True) as db:
            stage(db)
    assert Catalog(server).evict(asset_id)["replica"]["status"] == "evicted"
    assert not destination.exists()


def test_stage_asset_rechecks_after_review_and_rejects_external_paths(
    connection, tmp_path
):
    server, _, job, _, client = connection
    source = tmp_path / "output-two"
    source.mkdir()
    (source / "weights").write_bytes(b"123")
    pointer = worker_files.upload_tree(client, "worker-one", job, source)
    dest = server.root / "artifacts" / uuid.uuid4().hex
    worker_files.materialize(server, job, pointer, dest)
    descriptor = dict(
        id=uuid.uuid4().hex,
        kind="model",
        manifest=pointer["manifest"],
        manifest_digest=pointer["manifest"]["digest"],
        metadata={},
    )
    stage = worker_files.stage_asset(server, descriptor, dest)
    (dest / "weights").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        with server.db(True) as db:
            stage(db)
    with pytest.raises(ValueError, match="managed artifact"):
        worker_files.stage_asset(server, descriptor, source)
