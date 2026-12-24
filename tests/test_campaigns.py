"""Campaign branches persist, honor approval, and dispatch at most once."""

from collections import Counter

import pytest

from lorafactory import campaigns
from lorafactory.catalog import Catalog
from lorafactory.store import Conflict, Store, encode


@pytest.fixture
def setup(tmp_path, monkeypatch):
    store = Store(tmp_path / "workspace")
    catalog = Catalog(store)
    root = tmp_path / "inputs"
    root.mkdir()
    model_file = root / "model.gguf"
    model_file.write_bytes(b"model")
    base = catalog.import_local(str(model_file), "model")
    adapter_file = root / "adapter.gguf"
    adapter_file.write_bytes(b"old-adapter")
    adapter = catalog.import_local(
        str(adapter_file),
        "adapter",
        metadata={
            "target_base_id": base["id"],
            "target_base_digest": base["manifest_digest"],
        },
    )
    specialist = store.put("specialist", {"name": "classifier", "mix_id": "prepared"})
    workload = store.put(
        "benchmark_workload",
        {
            "name": "tasks",
            "cases": [{"id": "one", "prompt": "x", "expected": "y"}],
            "mode": "custom_prompt",
        },
    )
    decisions = {}
    monkeypatch.setattr(
        campaigns,
        "_approval",
        lambda _store, kind, uid: decisions.get((kind, uid), "released"),
    )
    calls = []
    original = store.call

    def dispatch(action, p):
        calls.append((action, p))
        if action == "factory_preview":
            return {
                "plan": {
                    "digest": "training-digest",
                    "rows": [{"eligible": True, "reasons": []}],
                }
            }
        if action == "factory_launch":
            assert p["expected_digest"] == "training-digest"
            return {
                "jobs": [
                    store.enqueue(
                        "factory_train",
                        {"plan": {"digest": "training-digest", "method": "direct_sft"}},
                    )
                ]
            }
        if action == "benchmark_probe":
            return store.enqueue("benchmark_probe", p)
        if action == "benchmark_preview":
            trials = (
                (2 if p.get("adapters") else 1) * len(p["workloads"]) * p["repetitions"]
            )
            return {
                "cells": [{"eligible": True}],
                "counts": {"trials": trials, "excluded_cells": 0},
                "manifest_hash": "frozen",
                "resolved": {"engines": [{"id": p["engines"][0]}]},
            }
        if action == "benchmark_freeze":
            trials = 2 * len(p["workloads"]) * p["repetitions"]
            return store.put(
                "benchmark_experiment",
                {
                    "state": "frozen",
                    "selection": p,
                    "plan": {"counts": {"trials": trials}},
                },
            )
        if action == "benchmark_launch":
            return {
                "jobs": [
                    store.enqueue(
                        "benchmark_trial",
                        {"experiment_id": p["id"], "trial_id": str(i)},
                    )["id"]
                    for i in range(p["job_budget"])
                ]
            }
        return original(action, p)

    monkeypatch.setattr(store, "call", dispatch)
    return store, catalog, base, adapter, specialist, workload, decisions, calls, root


def entries(env):
    _, _, base, adapter, specialist, workload, _, _, _ = env
    combined = {
        "base_id": base["id"],
        "specialist_id": specialist["id"],
        "workload_ids": [workload["id"]],
        "repetitions": 1,
    }
    independent = {
        "base_id": base["id"],
        "adapter_id": adapter["id"],
        "workload_ids": [workload["id"]],
        "repetitions": 1,
    }
    return combined, independent


def submit(store, rows, budget=20):
    params = {"name": "campaign", "entries": rows, "job_budget": budget}
    review = campaigns.handle(store, "campaign_preview", params)
    campaign = campaigns.handle(
        store, "campaign_submit", {**params, "digest": review["digest"]}
    )
    return params, review, campaign


def update_job(store, uid, status, result=None, error=None):
    with store.db(True) as db:
        db.execute(
            "UPDATE jobs SET status=?,result=?,error=? WHERE id=?",
            (status, encode(result) if result else None, error, uid),
        )


def test_preview_is_pure_budgeted_and_rejects_duplicates(setup):
    store, _, _, _, _, _, _, _, _ = setup
    combined, independent = entries(setup)
    params = {"name": "jobs", "entries": [combined, independent], "job_budget": 6}
    review = campaigns.preview(store, params)
    assert review["plan"]["total_jobs"] == 7 and not review["plan"]["eligible"]
    assert not store.jobs() and not store.list("campaign")
    with pytest.raises(ValueError, match="Duplicate"):
        campaigns.preview(store, {**params, "entries": [combined, combined]})
    variants = [combined, {**combined, "preset": {"steps": 2}}]
    assert (
        len(
            campaigns.preview(store, {**params, "entries": variants, "job_budget": 20})[
                "plan"
            ]["entries"]
        )
        == 2
    )
    with pytest.raises(ValueError, match="exactly one"):
        campaigns.preview(
            store,
            {
                **params,
                "entries": [{**combined, "adapter_id": independent["adapter_id"]}],
            },
        )


def test_stale_submit_idempotency_and_training_only(setup):
    store, _, _, _, _, _, _, _, _ = setup
    combined, _ = entries(setup)
    training = {**combined, "workload_ids": []}
    params, review, campaign = submit(store, [training])
    assert (
        campaigns.handle(
            store, "campaign_submit", {**params, "digest": review["digest"]}
        )["id"]
        == campaign["id"]
    )
    assert len(store.list("campaign")) == 1
    with pytest.raises(Conflict, match="changed"):
        campaigns.handle(
            store,
            "campaign_submit",
            {**params, "name": "changed", "digest": review["digest"]},
        )
    campaigns.tick(store)
    row = store.get(campaign["id"])["entries"][0]
    assert row["phase"] == "training_result" and row["training_job_id"]
    campaigns.tick(store)
    assert len(store.jobs()) == 1
    update_job(
        store,
        row["training_job_id"],
        "succeeded",
        {"asset": {"id": "produced", "manifest_digest": "a" * 64}},
    )
    campaigns.tick(store)
    campaigns.tick(store)
    assert store.get(campaign["id"])["entries"][0]["phase"] == "adapter_approval"
    setup[6][("adapter", "produced")] = "approved"
    campaigns.tick(store)
    assert store.get(campaign["id"])["status"] == "completed"


def test_bulk_tick_checkpoints_once_only_when_progress_changes(setup, monkeypatch):
    store = setup[0]
    _, _, campaign = submit(store, list(entries(setup)), 7)
    writes = []
    save = campaigns._write

    def count_write(store, record):
        writes.append(record["id"])
        return save(store, record)

    monkeypatch.setattr(campaigns, "_write", count_write)
    campaigns.tick(store)
    assert writes == [campaign["id"]]
    waiting = store.get(campaign["id"])
    assert all(row["status"] == "running" for row in waiting["entries"])
    campaigns.tick(store)
    assert store.get(campaign["id"]) == waiting
    assert writes == [campaign["id"]]


def test_retired_campaign_branch_is_not_converted_to_sft(setup):
    store = setup[0]
    _, _, campaign = submit(store, list(entries(setup)), 7)
    campaign["entries"][0]["training"]["plan"]["method"] = "cross_lora"
    campaigns._write(store, campaign)
    campaigns.tick(store)
    retired, ordinary = store.get(campaign["id"])["entries"]
    assert retired["status"] == "blocked" and "retired" in retired["error"]
    assert ordinary["phase"] == "probe_result"
    assert [job["action"] for job in store.jobs()] == ["benchmark_probe"]


def test_retry_submitted_campaign_after_reviewed_input_changes(setup):
    store, _, _, _, specialist, _, _, _, _ = setup
    combined, _ = entries(setup)
    params, review, campaign = submit(store, [{**combined, "workload_ids": []}])
    store.put("specialist", {**specialist, "name": "changed"}, specialist["id"])
    assert (
        store.command("campaign_submit", {**params, "digest": review["digest"]})["id"]
        == campaign["id"]
    )
    with pytest.raises(Conflict, match="changed"):
        store.command(
            "campaign_submit",
            {**params, "name": "different", "digest": review["digest"]},
        )
    assert len(store.list("campaign")) == 1
    assert not store.jobs()


@pytest.mark.parametrize("change", ["disable", "demote"])
def test_campaign_blocks_remaining_work_when_submitter_loses_admin(setup, change):
    store, _, _, _, _, _, _, _, _ = setup
    combined, _ = entries(setup)
    account = store.command("user_save", {"name": "Admin", "role": "admin"})
    params = {
        "name": "owned",
        "entries": [{**combined, "workload_ids": []}],
        "job_budget": 1,
    }
    review = store.command("campaign_preview", params, actor="admin:" + account["id"])
    campaign = store.command(
        "campaign_submit",
        {**params, "digest": review["digest"]},
        actor="admin:" + account["id"],
    )
    if change == "disable":
        store.command("user_disable", {"id": account["id"]})
    else:
        store.command(
            "user_save", {"id": account["id"], "name": "Admin", "role": "user"}
        )
    campaigns.tick(store)
    current = store.get(campaign["id"], "campaign")
    assert current["status"] == "completed_with_failures"
    assert current["entries"][0]["status"] == "blocked"
    assert "no longer an administrator" in current["entries"][0]["error"]
    assert not store.jobs()
    campaigns.tick(store)
    assert not store.jobs()


@pytest.mark.parametrize("tick_before_claim", [True, False])
def test_queued_stage_checks_original_submitter_before_running(
    setup, tick_before_claim
):
    from lorafactory.runner import claim

    store = setup[0]
    combined, _ = entries(setup)
    admin = store.command("user_save", {"name": "Admin", "role": "admin"})
    actor = "admin:" + admin["id"]
    params = {"name": "queued", "entries": [combined], "job_budget": 4}
    review = store.command("campaign_preview", params, actor=actor)
    store.command(
        "campaign_submit", {**params, "digest": review["digest"]}, actor=actor
    )
    campaigns.tick(store)
    (job,) = store.jobs()
    assert job["status"] == "queued"
    store.command("user_save", {"id": admin["id"], "name": "Admin", "role": "user"})
    if tick_before_claim:
        campaigns.tick(store)
    assert claim(store) is None
    assert store.job(job["id"])["status"] == "cancelled"
    campaigns.tick(store)
    store.command("user_save", {"id": admin["id"], "name": "Admin", "role": "admin"})
    assert claim(store) is None
    assert store.list("campaign")[0]["status"] == "completed_with_failures"


def test_demoted_campaign_does_not_schedule_after_an_active_job(setup):
    store, _, _, _, _, _, _, _, _ = setup
    combined, _ = entries(setup)
    account = store.command("user_save", {"name": "Admin", "role": "admin"})
    params = {
        "name": "active",
        "entries": [{**combined, "workload_ids": []}],
        "job_budget": 1,
    }
    actor = "admin:" + account["id"]
    review = store.command("campaign_preview", params, actor=actor)
    campaign = store.command(
        "campaign_submit", {**params, "digest": review["digest"]}, actor=actor
    )
    campaigns.tick(store)
    job = store.jobs()[0]
    update_job(store, job["id"], "running")
    store.command("user_save", {"id": account["id"], "name": "Admin", "role": "user"})
    campaigns.tick(store)
    current = store.get(campaign["id"], "campaign")
    assert current["entries"][0]["status"] == "blocked"
    assert current["status"] == "completed_with_failures"
    assert store.job(job["id"])["status"] == "running"
    update_job(
        store,
        job["id"],
        "succeeded",
        {"asset": {"id": "produced", "manifest_digest": "a" * 64}},
    )
    campaigns.tick(store)
    assert store.get(campaign["id"], "campaign")["status"] == "completed_with_failures"
    assert len(store.jobs()) == 1


def test_independent_and_dependent_branches_wait_for_exact_approval(setup):
    store, catalog, base, adapter, specialist, workload, decisions, calls, root = setup
    combined, independent = entries(setup)
    _, _, campaign = submit(store, [combined, independent], 7)
    cid = campaign["id"]
    campaigns.tick(store)
    rows = store.get(cid)["entries"]
    train, probe = rows[0]["training_job_id"], rows[1]["probe_job_id"]
    update_job(store, probe, "succeeded", {"passed": True})
    new_path = root / "new-adapter.gguf"
    new_path.write_bytes(b"new-adapter")
    produced = catalog.import_local(
        str(new_path),
        "adapter",
        metadata={
            "target_base_id": base["id"],
            "target_base_digest": base["manifest_digest"],
        },
    )
    decisions[("adapter", produced["id"])] = "pending"
    update_job(
        store,
        train,
        "succeeded",
        {
            "asset": {
                "id": produced["id"],
                "manifest_digest": produced["manifest_digest"],
            }
        },
    )
    for _ in range(5):
        campaigns.tick(store)
    rows = store.get(cid)["entries"]
    assert rows[0]["phase"] == "adapter_approval"
    assert rows[1]["phase"] == "benchmark_result"
    assert len(rows[1]["trial_job_ids"]) == 2
    assert not rows[0].get("probe_job_id")
    decisions[("adapter", produced["id"])] = "approved"
    campaigns.tick(store)
    campaigns.tick(store)
    row = store.get(cid)["entries"][0]
    assert row["probe_job_id"] != probe
    update_job(store, row["probe_job_id"], "succeeded", {"passed": True})
    for _ in range(4):
        campaigns.tick(store)
    rows = store.get(cid)["entries"]
    assert rows[0]["phase"] == "benchmark_result"
    assert len(store.jobs()) == 7
    for row in rows:
        for n, uid in enumerate(row["trial_job_ids"]):
            tid = "trial-" + uid
            decisions[("benchmark", tid)] = "pending"
            update_job(store, uid, "succeeded", {"trial_id": tid})
    campaigns.tick(store)
    campaigns.tick(store)
    assert all(
        row["phase"] == "benchmark_approval" for row in store.get(cid)["entries"]
    )
    for row in store.get(cid)["entries"]:
        for tid in row["trial_ids"]:
            decisions[("benchmark", tid)] = "approved"
    campaigns.tick(store)
    assert store.get(cid)["status"] == "completed"
    assert Counter(action for action, _ in calls)["benchmark_probe"] == 2


def test_rejection_isolated_and_cancel_preserves_other_jobs(setup):
    store, _, _, _, _, _, decisions, _, _ = setup
    combined, independent = entries(setup)
    _, _, campaign = submit(store, [combined, independent], 7)
    campaigns.tick(store)
    cid = campaign["id"]
    first, second = store.get(cid)["entries"]
    update_job(
        store,
        first["training_job_id"],
        "succeeded",
        {"asset": {"id": "rejected", "manifest_digest": "a" * 64}},
    )
    decisions[("adapter", "rejected")] = "rejected"
    campaigns.tick(store)
    campaigns.tick(store)
    first, second = store.get(cid)["entries"]
    assert first["status"] == "blocked" and "rejected" in first["error"]
    assert second["status"] == "running"
    unrelated = store.enqueue("worker_probe", {"worker_id": "local"})
    cancelled = campaigns.handle(store, "campaign_cancel", {"id": cid})
    assert cancelled["status"] == "cancelled"
    assert store.job(second["probe_job_id"])["status"] == "cancelled"
    assert store.job(unrelated["id"])["status"] == "queued"


def test_crash_after_enqueue_is_recovered_without_second_job(setup):
    store, _, _, _, _, _, _, _, _ = setup
    combined, _ = entries(setup)
    _, _, campaign = submit(store, [{**combined, "workload_ids": []}])
    row = campaign["entries"][0]
    actor = campaigns._actor(campaign, row, "training")
    from lorafactory.store import local

    local.actor = actor
    try:
        orphan = store.enqueue(
            "factory_train",
            {"plan": {"digest": "training-digest", "method": "direct_sft"}},
        )
    finally:
        local.actor = "owner"
    campaigns.tick(store)
    current = store.get(campaign["id"])["entries"][0]
    assert current["training_job_id"] == orphan["id"]
    assert len(store.jobs()) == 1


def test_cancel_finds_job_after_enqueue_before_campaign_checkpoint(setup):
    store, _, _, _, _, _, _, _, _ = setup
    combined, _ = entries(setup)
    _, _, campaign = submit(store, [{**combined, "workload_ids": []}])
    from lorafactory.store import local

    local.actor = campaigns._actor(campaign, campaign["entries"][0], "training")
    try:
        orphan = store.enqueue("factory_train", {"plan": {"digest": "training-digest"}})
    finally:
        local.actor = "owner"
    cancelled = campaigns.handle(store, "campaign_cancel", {"id": campaign["id"]})
    assert cancelled["status"] == "cancelled"
    assert store.job(orphan["id"])["status"] == "cancelled"
    campaigns.tick(store)
    assert len(store.jobs()) == 1


def test_changed_frozen_inputs_block_one_branch_only(setup):
    store, _, _, _, specialist, _, _, _, _ = setup
    combined, independent = entries(setup)
    _, _, campaign = submit(store, [combined, independent], 7)
    store.put("specialist", {**specialist, "name": "changed"}, specialist["id"])
    campaigns.tick(store)
    rows = store.get(campaign["id"])["entries"]
    assert rows[0]["status"] == "blocked" and "Specialist changed" in rows[0]["error"]
    assert rows[1]["phase"] == "probe_result" and rows[1]["probe_job_id"]
    assert len(store.jobs()) == 1


def test_recovered_job_must_match_reviewed_training_plan(setup):
    store, _, _, _, _, _, _, _, _ = setup
    combined, _ = entries(setup)
    _, _, campaign = submit(store, [{**combined, "workload_ids": []}])
    from lorafactory.store import local

    local.actor = campaigns._actor(campaign, campaign["entries"][0], "training")
    try:
        store.enqueue("factory_train", {"plan": {"digest": "different"}})
    finally:
        local.actor = "owner"
    campaigns.tick(store)
    row = store.get(campaign["id"])["entries"][0]
    assert row["status"] == "blocked" and "reviewed plan" in row["error"]
    assert len(store.jobs()) == 1
