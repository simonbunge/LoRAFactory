"""Private candidates, immutable provenance, and atomic administrator decisions."""

import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest

from lorafactory import approvals
from lorafactory.catalog import Catalog
from lorafactory.store import Conflict, Store, local


@contextmanager
def acting(actor):
    previous = getattr(local, "actor", "owner")
    local.actor = actor
    try:
        yield
    finally:
        local.actor = previous


def call(store, actor, action, params):
    with acting(actor):
        return approvals.handle(store, action, params)


def create_job(
    store, actor, action="factory_train", status="succeeded", attempt=1, worker="local"
):
    job_id = uuid.uuid4().hex
    with store.db(True) as db:
        db.execute(
            """INSERT INTO jobs(id,action,payload,status,attempt,created,updated,dependencies,actor,worker)
                      VALUES (?,?,?,?,?,1,1,'[]',?,?)""",
            (
                job_id,
                action,
                json.dumps({"base_id": "model-1", "dataset_id": "private-data"}),
                status,
                attempt,
                actor,
                worker,
            ),
        )
    return store.job(job_id)


def register(store, job, kind, output_id, contributor=None):
    with store.db(True) as db:
        return approvals.register_db(db, job, kind, output_id, contributor)


@pytest.fixture
def fixture(tmp_path):
    store = Store(tmp_path / "center")
    with store.db(True) as db:
        approvals.ensure(db)
    catalog = Catalog(store)
    asset_source = tmp_path / "adapter"
    asset_source.mkdir()
    (asset_source / "adapter_config.json").write_text("{}")
    (asset_source / "adapter_model.safetensors").write_bytes(b"fixture")
    adapter = catalog.import_local(str(asset_source), "adapter", name="candidate")
    a = create_job(store, "user:alice")
    b = create_job(store, "user:bob", "benchmark_trial", worker="node-b")
    trial = store.put(
        "benchmark_result", {"job_id": b["id"], "results": [{"output": "private"}]}
    )
    score = store.put(
        "benchmark_score_pass", {"trial_id": trial["id"], "score": {"task_success": 1}}
    )
    register(store, a, "adapter", adapter["id"], "alice")
    register(store, b, "benchmark", trial["id"], "bob")
    return store, adapter, trial, score, a, b


def test_candidate_visibility_evidence_and_legacy(fixture):
    store, adapter, trial, score, a, b = fixture
    for kind, output in [("adapter", adapter["id"]), ("benchmark", trial["id"])]:
        assert approvals.status(store, kind, output) == "pending"
        with store.db() as db:
            assert output in approvals.hidden_db(db, kind)
    assert approvals.status(store, "adapter", "preexisting") == "released"
    alice = call(store, "user:alice", "approval_list", {})
    assert [x["output_id"] for x in alice["items"]] == [adapter["id"]]
    assert alice["counts"] == {"pending": 1, "approved": 0, "rejected": 0}
    assert (
        call(store, "user:bob", "approval_list", {})["items"][0]["output_id"]
        == trial["id"]
    )
    assert call(store, "admin:manager", "approval_list", {})["total"] == 2
    assert call(store, "mcp", "approval_list", {})["total"] == 2
    evidence = call(
        store,
        "user:alice",
        "approval_get",
        {"kind": "adapter", "output_id": adapter["id"]},
    )
    assert evidence["candidate"]["job_id"] == a["id"]
    assert evidence["candidate"]["lineage"]["base_id"] == "model-1"
    assert (
        evidence["evidence"]["asset"]["manifest_digest"] == adapter["manifest_digest"]
    )
    evidence = call(
        store,
        "user:bob",
        "approval_get",
        {"kind": "benchmark", "output_id": trial["id"]},
    )
    assert evidence["evidence"]["trial"]["id"] == trial["id"]
    assert [x["id"] for x in evidence["evidence"]["scores"]] == [score["id"]]
    with pytest.raises(ValueError, match="unavailable"):
        call(
            store,
            "user:bob",
            "approval_get",
            {"kind": "adapter", "output_id": adapter["id"]},
        )
    with pytest.raises(PermissionError):
        call(store, "unknown", "approval_list", {})


def test_approved_and_rejected_decisions_update_history_and_counts(fixture):
    store, adapter, trial, _, _, _ = fixture
    selected = [{"kind": "adapter", "output_id": adapter["id"]}]
    with pytest.raises(PermissionError):
        call(
            store,
            "user:alice",
            "approval_decide",
            {"items": selected, "decision": "approved"},
        )
    with pytest.raises(ValueError, match="reason"):
        call(
            store,
            "owner",
            "approval_decide",
            {
                "items": [{"kind": "benchmark", "output_id": trial["id"]}],
                "decision": "rejected",
            },
        )
    r = call(
        store,
        "admin:reviewer",
        "approval_decide",
        {"items": selected, "decision": "approved", "reason": "verified"},
    )
    assert r["items"][0]["reviewer"] == "admin:reviewer"
    assert r["items"][0]["history"][0]["reason"] == "verified"
    r = call(
        store,
        "owner",
        "approval_decide",
        {
            "items": [{"kind": "benchmark", "output_id": trial["id"]}],
            "decision": "rejected",
            "reason": "Wrong reference",
        },
    )
    assert r["items"][0]["reason"] == "Wrong reference"
    assert approvals.status(store, "adapter", adapter["id"]) == "approved"
    assert approvals.status(store, "benchmark", trial["id"]) == "rejected"
    counts = call(store, "owner", "approval_list", {"status": "approved"})
    assert counts["total"] == 1 and counts["counts"] == {
        "pending": 0,
        "approved": 1,
        "rejected": 1,
    }
    with store.db() as db:
        assert adapter["id"] not in approvals.hidden_db(db, "adapter")
        assert trial["id"] in approvals.hidden_db(db, "benchmark")
    with pytest.raises(Conflict, match="already"):
        call(
            store,
            "owner",
            "approval_decide",
            {"items": selected, "decision": "approved"},
        )


def test_atomic_multi_selection_rolls_back_if_any_conflicts(fixture):
    store, adapter, trial, _, _, _ = fixture
    first = {"kind": "adapter", "output_id": adapter["id"]}
    second = {"kind": "benchmark", "output_id": trial["id"]}
    call(store, "owner", "approval_decide", {"items": [first], "decision": "approved"})
    with pytest.raises(Conflict, match="already"):
        call(
            store,
            "owner",
            "approval_decide",
            {"items": [second, first], "decision": "rejected", "reason": "test"},
        )
    assert approvals.status(store, "benchmark", trial["id"]) == "pending"
    with pytest.raises(ValueError, match="once"):
        call(
            store,
            "owner",
            "approval_decide",
            {"items": [second, second], "decision": "approved"},
        )


def test_attempt_provenance_idempotency_and_no_failed_local(fixture, tmp_path):
    store, adapter, _, _, job, _ = fixture
    assert (
        register(store, job, "adapter", adapter["id"], "alice")["job_id"] == job["id"]
    )
    with pytest.raises(Conflict, match="provenance"):
        register(store, job, "adapter", adapter["id"], "different")
    other = create_job(store, "user:bob")
    with pytest.raises(Conflict, match="different producing"):
        register(store, other, "adapter", adapter["id"])
    running = create_job(store, "user:alice", status="running")
    pending_id = uuid.uuid4().hex
    register(store, running, "adapter", pending_id)
    with pytest.raises(Conflict, match="not completed"):
        call(
            store,
            "owner",
            "approval_decide",
            {
                "items": [{"kind": "adapter", "output_id": pending_id}],
                "decision": "approved",
            },
        )
    failed = create_job(store, "user:alice", status="failed")
    with pytest.raises(ValueError, match="failed local"):
        register(store, failed, "adapter", uuid.uuid4().hex)
    partial = create_job(
        store, "user:alice", action="remote_execute", status="failed", worker="node-a"
    )
    source = tmp_path / "remote-adapter"
    source.mkdir()
    (source / "weights").write_bytes(b"adapter")
    uid = Catalog(store).import_local(str(source), "adapter")["id"]
    register(store, partial, "adapter", uid)
    call(
        store,
        "owner",
        "approval_decide",
        {"items": [{"kind": "adapter", "output_id": uid}], "decision": "approved"},
    )
    assert approvals.status(store, "adapter", uid) == "approved"


def test_successful_outputs_of_partial_batch_stay_reviewable_during_retry(tmp_path):
    from lorafactory import runner

    store = Store(tmp_path / "centre")
    job = store.enqueue(
        "remote_execute", {"worker_id": "remote-a", "operation": "benchmark_launch"}
    )
    first = runner.claim(store, "remote-a")
    trial = store.put("benchmark_result", {"results": [{"output": "first"}]})
    item = {"kind": "benchmark", "output_id": trial["id"]}

    def commit(db, user_id):
        approvals.register_db(db, first, "benchmark", trial["id"])

    assert runner.finish(
        store, first, "failed", error="Other cell failed", commit=commit
    )
    runner.control(store, job["id"], "retry")
    assert runner.claim(store, "remote-a")["attempt"] == 2
    assert not store.list("benchmark_result")
    decision = store.command(
        "approval_decide", {"items": [item], "decision": "approved"}
    )
    assert decision["items"][0]["attempt"] == 1
    assert store.get(trial["id"]) == trial


def test_rejection_cancels_only_the_matching_kit(fixture):
    from lorafactory import runner

    store, adapter, _, _, job, _ = fixture
    with store.db(True) as db:
        store.insert_job(
            db,
            "held-kit",
            "trans_kit_job",
            {"plan": {"adapter": {"id": adapter["id"]}}},
            "owner",
            job["id"],
        )
    other = store.enqueue("worker_probe", {"worker_id": "local"})
    assert runner.claim(store)["id"] == other["id"]
    assert store.job("held-kit")["status"] == "blocked"
    runner.finish(store, store.job(other["id"]), "succeeded")
    call(
        store,
        "owner",
        "approval_decide",
        {
            "items": [{"kind": "adapter", "output_id": adapter["id"]}],
            "decision": "rejected",
            "reason": "Unsuitable teacher",
        },
    )
    assert runner.claim(store) is None
    assert store.job("held-kit")["status"] == "cancelled"
    assert "rejected" in store.job("held-kit")["message"]


@pytest.mark.parametrize("kind", ["benchmark", "adapter"])
def test_private_upload_between_visibility_and_listing_stays_hidden(
    tmp_path, monkeypatch, kind
):
    from lorafactory import release_gate, runner

    reader = Store(tmp_path / "centre")
    producer = Store(reader.root)
    catalogue = Catalog(reader)
    writer = Catalog(producer)
    if kind == "adapter":
        reader.enqueue("factory_train", {})
    else:
        reader.enqueue("benchmark_trial", {"experiment_id": "concurrent-reader"})
    job = runner.claim(reader)
    producer.lease = job["id"], job["attempt"]
    hidden = release_gate.hidden
    staged = []

    def interleave(store, db, output_kind):
        private = hidden(store, db, output_kind)
        if store is reader and not staged and output_kind == kind:
            if kind == "benchmark":
                staged.append(producer.put("benchmark_result", {"job_id": job["id"]}))
            else:
                source = tmp_path / "candidate"
                source.mkdir()
                (source / "adapter_config.json").write_text("{}")
                (source / "adapter_model.safetensors").write_bytes(b"fixture")
                staged.append(writer.import_local(str(source), "adapter"))
        return private

    monkeypatch.setattr(release_gate, "hidden", interleave)
    listing = (
        catalogue.list_assets
        if kind == "adapter"
        else lambda: reader.list("benchmark_result")
    )
    assert listing() == []
    assert len(staged) == 1
    assert listing() == []
    assert runner.finish(reader, job, "succeeded")
    assert listing() == []
    assert approvals.status(reader, kind, staged[0]["id"]) == "pending"


def test_concurrent_decisions_release_once(fixture):
    store, adapter, _, _, _, _ = fixture
    barrier = threading.Barrier(2)
    selection = [{"kind": "adapter", "output_id": adapter["id"]}]

    def decide(reviewer):
        barrier.wait(timeout=5)
        try:
            call(
                store,
                reviewer,
                "approval_decide",
                {"items": selection, "decision": "approved"},
            )
            return "approved"
        except Conflict:
            return "conflict"

    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(decide, ["owner", "admin:other"]))
    assert sorted(outcomes) == ["approved", "conflict"]
    details = call(store, "owner", "approval_get", selection[0])
    assert len(details["candidate"]["history"]) == 1


def test_candidate_count_and_pagination_are_stable(fixture):
    store, adapter, trial, _, _, _ = fixture
    for _ in range(4):
        j = create_job(store, "user:alice")
        register(store, j, "adapter", uuid.uuid4().hex)
    ids = []
    for offset in range(0, 5, 2):
        result = call(
            store,
            "user:alice",
            "approval_list",
            {"offset": offset, "limit": 2, "kind": "adapter"},
        )
        assert result["total"] == 5 and result["counts"]["pending"] == 5
        ids += [item["output_id"] for item in result["items"]]
    assert len(set(ids)) == 5 and adapter["id"] in ids
    with pytest.raises(ValueError):
        call(store, "owner", "approval_list", {"offset": -1})
    with pytest.raises(ValueError):
        call(store, "owner", "approval_list", {"limit": 501})
