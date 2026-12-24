"""Run a real tiny campaign through both administrator approval gates."""

import json
import os

import pytest


@pytest.mark.parametrize("reject_sibling", [False, True])
def test_real_tiny_campaign_with_approval_and_comparison(
    tmp_path, request, monkeypatch, reject_sibling
):
    if not (request.config.getoption("--with-ml") or os.getenv("LF_TEST_ML") == "1"):
        pytest.skip("Run with --with-ml for the real CPU campaign")
    for module in ("torch", "transformers", "peft", "safetensors"):
        pytest.importorskip(module)
    for key, value in {
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "HF_HOME": str(tmp_path / "private-hub"),
    }.items():
        monkeypatch.setenv(key, value)

    from lorafactory import approvals, campaigns
    from lorafactory.catalog import Catalog
    from lorafactory.ml_cli import fixture
    from lorafactory.runner import run_once
    from lorafactory.store import Store

    store = Store(tmp_path / "workspace")
    catalog = Catalog(store)
    fixture(tmp_path / "model")
    base = catalog.import_local(str(tmp_path / "model"), "model")
    source = store.imports / "examples.jsonl"
    source.write_text(
        "\n".join(
            json.dumps({"prompt": f"question {value}", "completion": "yes"})
            for value in ("hello", "world", "red", "blue")
        ),
        encoding="utf-8",
    )
    dataset = catalog.import_local(str(source), "dataset")
    inspection = store.call("data_inspect", {"dataset_id": dataset["id"]})
    data = store.call(
        "data_prepare",
        {"dataset_id": dataset["id"], "expected_digest": inspection["digest"]},
    )["data"]
    mix = store.call("mix_create", {"items": [{"data_id": data["id"]}], "draws": 4})[
        "mix"
    ]
    specialist = store.call("specialist_create", {"name": "tiny", "mix_id": mix["id"]})[
        "specialist"
    ]
    workload = store.call(
        "benchmark_workload_create",
        {
            "name": "held out",
            "cases": [
                {"id": "q", "prompt": "test", "expected": "yes", "max_new_tokens": 1}
            ],
        },
    )
    params = {
        "name": "tiny combined",
        "entries": [
            {
                "base_id": base["id"],
                "specialist_id": specialist["id"],
                "preset": {"trainer": "cpu_reference", "steps": 1},
                "workload_ids": [workload["id"]],
                "engine_id": "transformers-local",
                "repetitions": 1,
            }
        ],
        "job_budget": 4,
    }
    if reject_sibling:
        other = store.call(
            "specialist_create", {"name": "second", "mix_id": mix["id"]}
        )["specialist"]
        params["entries"].append(
            {
                **params["entries"][0],
                "specialist_id": other["id"],
                "preset": {**params["entries"][0]["preset"], "seed": 7},
            }
        )
        params["job_budget"] = 8
    review = store.command("campaign_preview", params)
    assert review["plan"]["eligible"], review
    assert review["plan"]["total_jobs"] == params["job_budget"]
    assert not store.jobs() and not store.list("campaign")
    campaign = store.command("campaign_submit", {**params, "digest": review["digest"]})
    assert (
        store.command("campaign_submit", {**params, "digest": review["digest"]})["id"]
        == campaign["id"]
    )
    approved_adapter = approved_trials = False
    rejected_uid = None
    observed = set()
    for _ in range(35):
        # Reopen persisted state on each tick, including between approval and probe.
        store = Store(store.root)
        campaigns.tick(store)
        current = store.get(campaign["id"], "campaign")
        if reject_sibling:
            sibling = current["entries"][1]
            if sibling["phase"] == "adapter_approval" and rejected_uid is None:
                rejected_uid = sibling["produced_adapter_id"]
                store.command(
                    "approval_decide",
                    {
                        "items": [{"kind": "adapter", "output_id": rejected_uid}],
                        "decision": "rejected",
                        "reason": "Fixture exercises rejection of an independent branch",
                    },
                )
            assert not sibling.get("probe_job_id") and not sibling.get("experiment_id")
        row = current["entries"][0]
        observed.add(row["phase"])
        assert row["status"] != "blocked", row.get("error")
        if row["phase"] == "adapter_approval" and not approved_adapter:
            uid = row["produced_adapter_id"]
            assert approvals.status(store, "adapter", uid) == "pending"
            with pytest.raises(ValueError):
                catalog.get_asset(uid)
            campaigns.tick(store)
            assert (
                store.get(campaign["id"])["entries"][0]["phase"] == "adapter_approval"
            )
            store.command(
                "approval_decide",
                {
                    "items": [{"kind": "adapter", "output_id": uid}],
                    "decision": "approved",
                },
            )
            approved_adapter = True
        if row["phase"] == "benchmark_approval" and not approved_trials:
            assert len(row["trial_ids"]) == 2
            assert all(
                approvals.status(store, "benchmark", uid) == "pending"
                for uid in row["trial_ids"]
            )
            campaigns.tick(store)
            assert (
                store.get(campaign["id"])["entries"][0]["phase"] == "benchmark_approval"
            )
            store.command(
                "approval_decide",
                {
                    "items": [
                        {"kind": "benchmark", "output_id": uid}
                        for uid in row["trial_ids"]
                    ],
                    "decision": "approved",
                },
            )
            approved_trials = True
        job = run_once(store)
        if job:
            assert job["status"] == "succeeded", job.get("error")
        if current["status"] in ("completed", "completed_with_failures"):
            break
    else:
        pytest.fail("The campaign did not complete")
    assert approved_adapter and approved_trials
    assert {
        "training_result",
        "adapter_approval",
        "probe_result",
        "benchmark_result",
        "benchmark_approval",
        "done",
    } <= observed
    assert len(store.jobs()) == (5 if reject_sibling else 4)
    if reject_sibling:
        assert current["status"] == "completed_with_failures"
        assert current["entries"][1]["status"] == "blocked"
        assert approvals.status(store, "adapter", rejected_uid) == "rejected"
        with pytest.raises(ValueError):
            catalog.get_asset(rejected_uid)
    else:
        assert current["status"] == "completed"
    row = store.get(campaign["id"])["entries"][0]
    assert row["status"] == "completed" and row["produced_adapter_id"] != rejected_uid
    report = store.command("benchmark_comparison", {"id": row["experiment_id"]})
    assert report["comparison"]["count"] == 1
    assert len(report["facts"]) == 2
