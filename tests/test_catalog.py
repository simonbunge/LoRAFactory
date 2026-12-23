import json
import sqlite3
from contextlib import contextmanager

import pytest

from lorafactory.catalog import Catalog, execute, handle


class StoreStub:
    def __init__(self, root):
        self.root = root
        self.imports = root / "imports"
        self.imports.mkdir()
        self.jobs = []

    @contextmanager
    def db(self, write=False):
        with sqlite3.connect(self.root / "db.sqlite") as db:
            db.row_factory = sqlite3.Row
            yield db

    def enqueue(self, action, payload, dependencies=None):
        job = {"action": action, "payload": payload}
        self.jobs.append(job)
        return job

    def progress(self, *args):
        pass


def test_snapshot_pins_bytes_and_eviction_keeps_history(tmp_path):
    store = StoreStub(tmp_path)
    original = store.imports / "model"
    original.mkdir()
    (original / "config.json").write_text('{"test":1}')
    preview = handle(
        store, "catalog_preview", {"path": str(original), "kind": "model"}
    )["preview"]
    job = handle(
        store,
        "catalog_import",
        {
            **{k: preview[k] for k in ("path", "kind")},
            "expected_digest": preview["manifest"]["digest"],
        },
    )
    asset = execute(store, job["action"], job["payload"], "test")["asset"]
    (original / "config.json").write_text("modified")
    resolved = Catalog(store).resolve_verified(asset["id"], asset["revision"])
    assert (tmp_path / resolved["path"] / "config.json").read_text() == '{"test":1}'
    Catalog(store).evict(asset["id"])
    assert Catalog(store).get_asset(asset["id"])["replica"]["status"] == "evicted"
    with pytest.raises(ValueError, match="no verified"):
        Catalog(store).resolve_verified(asset["id"], asset["revision"])


def test_changed_preview_rejected_and_no_partial_entry(tmp_path):
    store = StoreStub(tmp_path)
    source = store.imports / "data.jsonl"
    source.write_text("first")
    catalog = Catalog(store)
    preview = catalog.preview_local(str(source), "dataset")
    source.write_text("second")
    with pytest.raises(ValueError, match="changed since preview"):
        catalog.import_local(
            str(source), "dataset", expected_digest=preview["manifest"]["digest"]
        )
    assert catalog.list_assets() == []


def test_linked_copy_change_and_adapter_lineage(tmp_path):
    store = StoreStub(tmp_path)
    source = store.imports / "adapter"
    source.mkdir()
    (source / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": "owner/base", "r": 8})
    )
    (source / "adapter.safetensors").write_bytes(b"test")
    catalog = Catalog(store)
    asset = catalog.import_local(str(source), "adapter", linked=True)
    assert asset["metadata"]["declared_base"] == "owner/base"
    assert asset["metadata"]["training_data"] == "unknown"
    (source / "adapter.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError, match="no verified"):
        catalog.resolve_verified(asset["id"], asset["revision"])
    assert catalog.get_asset(asset["id"])["replica"]["status"] == "changed"
    catalog.evict(asset["id"])
    assert source.exists()


def test_import_confined_and_lease_prevents_eviction(tmp_path):
    store = StoreStub(tmp_path)
    outside = tmp_path / "outside"
    outside.write_text("x")
    with pytest.raises(ValueError, match="within"):
        handle(store, "catalog_preview", {"path": str(outside), "kind": "model"})
    source = store.imports / "data"
    source.write_text("content")
    catalog = Catalog(store)
    asset = catalog.import_local(str(source), "dataset")
    with store.db() as db:
        db.execute(
            "INSERT INTO catalog_leases VALUES (?, ?)",
            (asset["replica"]["id"], "job-1"),
        )
    with pytest.raises(ValueError, match="leased"):
        catalog.evict(asset["id"])
    assert catalog.resolve_verified(asset["id"], asset["revision"])


def test_watch_dedup_review_failure_and_tick_recovery(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import huggingface_hub

    from lorafactory.catalog import tick
    from lorafactory.store import Store

    store = Store(tmp_path)
    row = SimpleNamespace(id="owner/model", sha="a" * 40)

    class FakeHub:
        def __init__(self, **kwargs):
            pass

        def list_models(self, **kwargs):
            return [row]

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHub)
    first = handle(
        store,
        "watch_save",
        {"name": "one", "cron": "* * * * *", "reviewer": "unavailable"},
    )["watch"]
    second = handle(store, "watch_save", {"name": "two", "cron": "* * * * *"})["watch"]
    for watch in (first, second):
        execute(
            store, "watch_scan", {"watch_id": watch["id"], "watch": watch}, "manual"
        )
    findings = store.list("finding")
    assert len(findings) == 1
    assert set(findings[0]["watches"]) == {first["id"], second["id"]}
    assert findings[0]["review"]["status"] == "failed"
    row.sha = "b" * 40
    execute(store, "watch_scan", {"watch_id": second["id"], "watch": second}, "manual")
    assert {x["revision"] for x in store.list("finding")} == {"a" * 40, "b" * 40}
    watch = store.get(first["id"], "watch")
    watch["next_fire"] = 0
    store.put("watch", watch, id=watch["id"])
    tick(store)
    tick(store)
    assert len([j for j in store.jobs() if j["action"] == "watch_scan"]) == 1


def test_publication_stops_on_changed_head(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import huggingface_hub

    from lorafactory.store import Store

    store = Store(tmp_path)
    folder = store.imports / "adapter"
    folder.mkdir()
    (folder / "adapter_config.json").write_text(
        '{"base_model_name_or_path":"owner/base"}'
    )
    (folder / "adapter_model.safetensors").write_bytes(b"test fixture")
    (folder / "private.json").write_text("sensitive")
    asset = Catalog(store).import_local(str(folder), "adapter")
    state = {"head": "a" * 40, "commits": 0}

    class FakeHub:
        def __init__(self, **kwargs):
            pass

        def repo_info(self, *args, **kwargs):
            return SimpleNamespace(sha=state["head"], siblings=[], private=True)

        def create_commit(self, **kwargs):
            state["commits"] += 1
            return SimpleNamespace(
                oid="b" * 40, commit_url="https://example.invalid/commit"
            )

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHub)
    preview = handle(
        store, "publication_preview", {"asset_id": asset["id"], "repo_id": "owner/dest"}
    )["preview"]
    assert "private.json" not in {f["path"] for f in preview["files"]}
    state["head"] = "b" * 40
    with pytest.raises(ValueError, match="Refresh"):
        execute(store, "publication_submit", {"preview": preview}, "manual")
    assert state["commits"] == 0


def test_hub_partial_copy_never_resolves_and_flags_are_per_process(
    tmp_path, monkeypatch
):
    import os

    import huggingface_hub

    import lorafactory.catalog as catalog_module
    from lorafactory.store import Store

    store = Store(tmp_path)
    files = [
        {"path": "config.json", "size": 2, "blob_id": "one"},
        {"path": "weights.bin", "size": 3, "blob_id": "two"},
    ]

    def full_preview(store, p):
        return {"files": files}

    observed = []

    def download(**kwargs):
        observed.append(os.environ.get("HF_XET_HIGH_PERFORMANCE"))
        destination = kwargs["local_dir"]
        destination.mkdir()
        for name in kwargs["allow_patterns"]:
            (destination / name).write_bytes(b"{}" if name == "config.json" else b"123")

    monkeypatch.setattr(catalog_module, "_hub_preview", full_preview)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", download)
    payload = {
        "repo_id": "owner/repo",
        "repo_type": "model",
        "revision": "a" * 40,
        "files": [files[0]],
        "kind": "model",
        "high_performance": True,
    }
    asset = execute(store, "hub_download", payload, "manual")["asset"]
    assert observed == ["1"]
    assert asset["replica"]["status"] == "partial"
    with pytest.raises(ValueError, match="no verified"):
        Catalog(store).resolve_verified(asset["id"], asset["manifest_digest"])
    payload["high_performance"] = False
    execute(store, "hub_download", payload, "manual")
    assert observed == ["1", None]


def test_subscription_review_failure_keeps_all_findings(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import huggingface_hub

    import lorafactory.profiles as profiles
    from lorafactory.store import Store

    store = Store(tmp_path)

    class FakeHub:
        def __init__(self, **kwargs):
            pass

        def list_models(self, **kwargs):
            return [
                SimpleNamespace(id="owner/a", sha="a" * 40),
                SimpleNamespace(id="owner/b", sha="b" * 40),
            ]

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHub)

    def fail(*args):
        raise ValueError("Subscription limit reached")

    monkeypatch.setattr(profiles, "invoke", fail)
    watch = handle(
        store, "watch_save", {"name": "one", "cron": "* * * * *", "reviewer": "profile"}
    )["watch"]
    execute(store, "watch_scan", {"watch_id": watch["id"], "watch": watch}, "manual")
    findings = store.list("finding")
    assert len(findings) == 2
    assert all(
        f["review"]["status"] == "failed" and "limit" in f["review"]["reason"]
        for f in findings
    )
    assert len(store.list("review")) == 2


def test_watch_continues_from_cursor_and_replays_after_complete(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import huggingface_hub

    from lorafactory.store import Store

    store = Store(tmp_path)
    rows = [SimpleNamespace(id=f"owner/{i}", sha=str(i) * 40) for i in range(3)]

    class FakeHub:
        def __init__(self, **kwargs):
            pass

        def list_models(self, **kwargs):
            return rows[: kwargs["limit"]]

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHub)
    watch = handle(
        store, "watch_save", {"name": "one", "cron": "* * * * *", "limit": 1}
    )["watch"]
    for index in range(3):
        watch = store.get(watch["id"], "watch")
        scan = execute(
            store, "watch_scan", {"watch_id": watch["id"], "watch": watch}, "manual"
        )["scan"]
        assert scan["partial"] == (index < 2)
    assert len(store.list("finding")) == 3
    assert store.get(watch["id"], "watch")["cursor"] == {}


def test_credentials_and_endpoint_fail_closed(tmp_path, monkeypatch):
    from lorafactory.catalog import _hub_endpoint, _hub_token
    from lorafactory.store import Store

    store = Store(tmp_path)
    monkeypatch.setenv("HF_TOKEN", "secret")
    with pytest.raises(ValueError):
        _hub_token("HF_TOKEN")
    with pytest.raises(ValueError):
        _hub_endpoint(store, "https://unapproved.example")


def test_publication_reconciles_lost_acknowledgement(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import huggingface_hub

    from lorafactory.store import Store

    store = Store(tmp_path)
    folder = store.imports / "adapter"
    folder.mkdir()
    (folder / "adapter_config.json").write_text(
        '{"base_model_name_or_path":"owner/base"}'
    )
    (folder / "adapter_model.safetensors").write_bytes(b"test fixture")
    asset = Catalog(store).import_local(str(folder), "adapter")
    state = {"head": "a" * 40, "marker": None, "files": {}}

    class FakeHub:
        def __init__(self, **kwargs):
            pass

        def repo_info(self, *args, **kwargs):
            return SimpleNamespace(sha=state["head"], siblings=[], private=True)

        def create_commit(self, **kwargs):
            state["head"] = "b" * 40
            state["marker"] = kwargs["commit_message"]
            for operation in kwargs["operations"]:
                from pathlib import Path

                source = operation.path_or_fileobj
                state["files"][operation.path_in_repo] = (
                    source if isinstance(source, bytes) else Path(source).read_bytes()
                )
            raise OSError("connection lost")

        def list_repo_commits(self, *args, **kwargs):
            return [SimpleNamespace(commit_id=state["head"], title=state["marker"])]

    def fake_download(**kwargs):
        path = tmp_path / ("download-" + kwargs["filename"])
        path.write_bytes(state["files"][kwargs["filename"]])
        return str(path)

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHub)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    preview = handle(
        store, "publication_preview", {"asset_id": asset["id"], "repo_id": "owner/dest"}
    )["preview"]
    job = store.enqueue("publication_submit", {"preview": preview})
    result = execute(store, "publication_submit", {"preview": preview}, job["id"])
    assert result["publication"]["reconciled"] is True
    assert result["publication"]["commit"] == "b" * 40


def test_transfer_lineage_shared_by_mcp_and_web_publication_redacts(
    tmp_path, monkeypatch
):
    from types import SimpleNamespace

    import huggingface_hub
    from fastapi.testclient import TestClient

    from lorafactory.main import create_app

    app = create_app(tmp_path, False, "token", ["read"])
    folder = tmp_path / "imports" / "transfer"
    folder.mkdir()
    (folder / "adapter_config.json").write_text(
        json.dumps(
            {
                "base_model_name_or_path": "/Users/private/base",
                "nested": {"api_key": "secret-value"},
            }
        )
    )
    (folder / "adapter_model.safetensors").write_bytes(b"fixture")
    (folder / "tokenizer_config.json").write_text(
        json.dumps({"path": "/Users/private/tokenizer"})
    )
    (folder / "teacher_outputs.json").write_text("private transfer content")
    asset = Catalog(app.state.store).import_local(
        str(folder),
        "adapter",
        metadata={
            "production_method": "trans_lora",
            "target_base_id": "target-fixture",
            "source_adapter_id": "source-fixture",
        },
    )

    class FakeHub:
        def __init__(self, **kwargs):
            pass

        def repo_info(self, *args, **kwargs):
            return SimpleNamespace(sha="a" * 40, siblings=[], private=True)

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHub)
    with TestClient(app, base_url="http://localhost:8790") as client:
        headers = {
            "Authorization": "Bearer token",
            "Accept": "application/json, text/event-stream",
        }

        def tool(name, params):
            response = client.post(
                "/mcp",
                headers=headers,
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": name, "arguments": {"params": params}},
                },
            )
            assert response.status_code == 200, response.text
            result = response.json()["result"]
            assert not result["isError"], result
            return result["structuredContent"]

        mcp_asset = tool("catalog_get", {"id": asset["id"]})["asset"]
        client.get("/")
        web_asset = client.post("/api/catalog_get", json={"id": asset["id"]}).json()[
            "asset"
        ]
        assert mcp_asset["metadata"] == web_asset["metadata"]
        assert web_asset["metadata"]["production_method"] == "trans_lora"
        preview = tool(
            "publication_preview", {"asset_id": asset["id"], "repo_id": "owner/dest"}
        )["preview"]
        assert "/Users/private" not in json.dumps(preview)
        assert "secret-value" not in json.dumps(preview)
        assert "teacher_outputs.json" not in {file["path"] for file in preview["files"]}
        assert any(
            "base_model_name_or_path" in field for field in preview["redactions"]
        )
        assert any(
            "tokenizer_config.json.path" in field for field in preview["redactions"]
        )
        from lorafactory.catalog import _publication_files

        root = Catalog(app.state.store).resolve_verified(
            asset["id"], asset["revision"]
        )["path"]
        entries, content, _ = _publication_files(
            __import__("pathlib").Path(root), asset
        )
        import hashlib

        assert all(
            hashlib.sha256(content[f["path"]]).hexdigest() == f["sha256"]
            for f in entries
            if f["path"] in content
        )


def test_discovery_classifies_nested_adapters_and_ambiguous(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import huggingface_hub

    from lorafactory.store import Store

    store = Store(tmp_path)
    files = [
        SimpleNamespace(rfilename=x)
        for x in (
            "config.json",
            "model.safetensors",
            "adapter_config.json",
            "nested/adapter_config.json",
        )
    ]
    rows = [
        SimpleNamespace(id="owner/mixed", sha="a" * 40, siblings=files, tags=[]),
        SimpleNamespace(id="owner/unclear", sha="b" * 40, siblings=[], tags=["peft"]),
    ]

    class FakeHub:
        def __init__(self, **kwargs):
            pass

        def list_models(self, **kwargs):
            return rows

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHub)
    watch = handle(
        store,
        "watch_save",
        {
            "name": "kinds",
            "cron": "0 9 * * *",
            "timezone": "Pacific/Auckland",
            "kinds": ["model", "adapter"],
        },
    )["watch"]
    assert len(watch["next_three_local"]) == 3
    assert all("T09:00:00" in instant for instant in watch["next_three_local"])
    execute(store, "watch_scan", {"watch_id": watch["id"], "watch": watch}, "manual")
    found = store.list("finding")
    mixed = [f for f in found if f["repo_id"] == "owner/mixed"]
    assert {(f["asset_kind"], f["subpath"]) for f in mixed} == {
        ("model", ""),
        ("adapter", ""),
        ("adapter", "nested"),
    }
    unclear = [
        f
        for f in found
        if f["repo_id"] == "owner/unclear" and f["asset_kind"] == "adapter"
    ][0]
    assert unclear["classification"] == "ambiguous" and unclear["evidence"]


def test_scan_failure_preserves_page_cursor(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import huggingface_hub

    from lorafactory.store import Store

    store = Store(tmp_path)
    rows = [SimpleNamespace(id=f"owner/{i}", sha=str(i) * 40) for i in range(4)]
    rows[2].sha = None

    class FakeHub:
        def __init__(self, **kwargs):
            pass

        def list_models(self, **kwargs):
            return rows[: kwargs["limit"]]

        def repo_info(self, repo_id, **kwargs):
            raise RuntimeError("temporary outage")

    monkeypatch.setattr(huggingface_hub, "HfApi", FakeHub)
    watch = handle(
        store, "watch_save", {"name": "watch", "cron": "* * * * *", "limit": 1}
    )["watch"]
    for _ in range(2):
        watch = store.get(watch["id"], "watch")
        execute(
            store, "watch_scan", {"watch_id": watch["id"], "watch": watch}, "manual"
        )
    watch = store.get(watch["id"], "watch")
    assert watch["cursor"]["model"] == 2
    scan = execute(
        store, "watch_scan", {"watch_id": watch["id"], "watch": watch}, "manual"
    )["scan"]
    assert scan["partial"] and scan["errors"]
    assert store.get(watch["id"], "watch")["cursor"]["model"] == 2
