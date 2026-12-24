"""Managed-server benchmarks pin the endpoint and verify adapter selection."""

import sys
from types import SimpleNamespace

import pytest

from lorafactory import benchmark
from lorafactory.catalog import Catalog
from lorafactory.runner import child, claim
from lorafactory.store import Store


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    store = Store(tmp_path / "workspace")
    catalog = Catalog(store)
    model_path = tmp_path / "source-model"
    adapter_path = tmp_path / "source-adapter"
    model_path.mkdir()
    adapter_path.mkdir()
    (model_path / "model.gguf").write_bytes(b"model-fixture")
    (adapter_path / "adapter.gguf").write_bytes(b"adapter-fixture")
    model = catalog.import_local(str(model_path), "model")
    adapter = catalog.import_local(
        str(adapter_path), "adapter", metadata={"target_base_id": model["id"]}
    )
    binding = {
        "server_id": "fixture",
        "instance_id": "one",
        "engine": "llama.cpp",
        "name": "fixture server",
        "endpoint": "http://127.0.0.1:23981",
        "model_id": model["id"],
        "model_digest": model["manifest_digest"],
        "adapter_id": adapter["id"],
        "adapter_digest": adapter["manifest_digest"],
        "installation_id": "install",
        "fingerprint": "a-frozen-fingerprint",
        "tag": "test-version",
        "plan_digest": "plan",
        "model_alias": "lf-base",
        "adapter_alias": "lf-adapter",
    }
    state = {"binding": binding, "calls": []}

    def server_binding(_, server_id):
        assert server_id == "fixture"
        if state["binding"] is None:
            raise ValueError("Managed server is offline")
        return dict(state["binding"])

    def infer(_, frozen, prompt, *, adapter_id, max_new_tokens, seed, timeout):
        assert frozen == state["binding"]
        state["calls"].append((prompt, adapter_id, max_new_tokens, seed, timeout))
        return {
            "text": "base" if adapter_id is None else "adapted",
            "input_tokens": 1,
            "output_tokens": 2,
            "active_adapter": adapter_id,
        }

    monkeypatch.setitem(
        sys.modules,
        "lorafactory.engines",
        SimpleNamespace(server_binding=server_binding, infer=infer),
    )
    workload = store.call(
        "benchmark_workload_create",
        {
            "name": "comparison",
            "cases": [{"id": "q", "prompt": "question", "expected": "adapted"}],
        },
    )
    spec = {
        "bases": [model["id"]],
        "engines": ["server:fixture"],
        "adapters": [adapter["id"]],
        "workloads": [workload["id"]],
    }
    return store, model, adapter, state, spec


def run_queued(store):
    job = claim(store)
    assert job
    child(store, job["id"], job["attempt"])
    store.lease = None
    return Store(store.root).job(job["id"])


def test_probe_is_bound_and_base_control_and_adapter_are_distinct(fixture):
    store, model, adapter, state, spec = fixture
    probe = store.call(
        "benchmark_probe",
        {
            "base_id": model["id"],
            "adapter_id": adapter["id"],
            "engine_id": "server:fixture",
        },
    )
    assert probe["payload"]["engine_binding"] == state["binding"]
    result = run_queued(store)
    assert result["status"] == "succeeded", result.get("error")
    observation = result["result"]
    assert observation["engine_binding_digest"] == benchmark.digest(state["binding"])
    assert observation["evidence"] == adapter["id"]
    plan = store.call("benchmark_preview", spec)
    assert plan["counts"]["matched_pairs"] == 1, plan
    assert plan["counts"]["excluded_cells"] == 0
    experiment = store.call("benchmark_freeze", spec)
    assert experiment["spec"]["engines"][0]["binding"] == state["binding"]
    jobs = store.call("benchmark_launch", {"id": experiment["id"]})["jobs"]
    results = [run_queued(store) for _ in jobs]
    assert all(result["status"] == "succeeded" for result in results)
    calls = [call[1] for call in state["calls"]]
    assert calls.count(None) == 1 and calls.count(adapter["id"]) == 2
    from scripts._fixture_approvals import review_store_outputs

    review_store_outputs(store, jobs, "benchmark", 2)
    trials = store.list("benchmark_result")
    assert len(trials) == 2
    assert all(t["engine_binding"] == state["binding"] for t in trials)
    assert {t["results"][0]["output_tokens"] for t in trials} == {2}
    comparison = store.call("benchmark_comparison", {"id": experiment["id"]})
    assert comparison["comparison"]["count"] == 1


def test_server_change_rejects_frozen_plans_and_invalidates_old_probes(fixture):
    store, model, adapter, state, spec = fixture
    store.call(
        "benchmark_probe",
        {
            "base_id": model["id"],
            "adapter_id": adapter["id"],
            "engine_id": "server:fixture",
        },
    )
    assert run_queued(store)["status"] == "succeeded"
    experiment = store.call("benchmark_freeze", spec)
    state["binding"] = {**state["binding"], "instance_id": "replacement"}
    with pytest.raises(ValueError, match="changed since preview"):
        store.call("benchmark_launch", {"id": experiment["id"]})
    preview = store.call("benchmark_preview", spec)
    assert preview["counts"]["controls"] == 1
    adapted = next(c for c in preview["cells"] if c["adapter"])
    assert not adapted["eligible"]
    assert "activation probe" in adapted["reason"]


def test_offline_server_and_wrong_assets_are_excluded(fixture, tmp_path):
    store, _, adapter, state, spec = fixture
    state["binding"] = None
    plan = store.call("benchmark_preview", spec)
    assert all(c["reason"] == "Managed server is offline" for c in plan["cells"])
    state["binding"] = {
        "model_id": "different-model",
        "model_digest": "other",
        "adapter_id": None,
        "adapter_digest": None,
    }
    plan = store.call("benchmark_preview", spec)
    assert all("different model" in c["reason"] for c in plan["cells"])
    source = tmp_path / "different-model"
    source.mkdir()
    (source / "model.gguf").write_bytes(b"other model")
    model2 = Catalog(store).import_local(str(source), "model")
    with pytest.raises(ValueError, match="target does not match"):
        store.call(
            "benchmark_probe",
            {
                "base_id": model2["id"],
                "adapter_id": adapter["id"],
                "engine_id": "server:fixture",
            },
        )


def test_server_restart_after_enqueue_fails_before_any_inference(fixture):
    store, _, _, state, spec = fixture
    spec["adapters"] = []
    experiment = store.call("benchmark_freeze", spec)
    store.call("benchmark_launch", {"id": experiment["id"]})
    state["binding"] = {**state["binding"], "instance_id": "replacement"}
    job = run_queued(store)
    assert job["status"] == "failed"
    assert "changed since preview" in job["error"]
    assert not state["calls"]


def test_managed_agent_workload_is_explicitly_excluded(fixture):
    store, _, _, _, spec = fixture
    workload = store.call(
        "benchmark_workload_create",
        {
            "name": "agent",
            "mode": "custom_agent",
            "cases": [{"id": "q", "prompt": "question", "expected": "answer"}],
        },
    )
    spec.update(workloads=[workload["id"]], harnesses=["agent-readonly"])
    plan = store.call("benchmark_preview", spec)
    assert plan["counts"]["eligible_cells"] == 0
    assert all("direct harness" in cell["reason"] for cell in plan["cells"])


@pytest.mark.parametrize(
    "active_adapter,tokens", [("wrong", 3), (None, None), (None, -1)]
)
def test_rejects_wrong_adapter_or_missing_token_measurement(
    fixture, monkeypatch, active_adapter, tokens
):
    store, _, _, state, spec = fixture
    spec["adapters"] = []
    experiment = store.call("benchmark_freeze", spec)
    store.call("benchmark_launch", {"id": experiment["id"]})
    monkeypatch.setitem(
        sys.modules,
        "lorafactory.engines",
        SimpleNamespace(
            server_binding=lambda *_: state["binding"],
            infer=lambda *_, **__: {
                "text": "answer",
                "active_adapter": active_adapter,
                "output_tokens": tokens,
            },
        ),
    )
    job = run_queued(store)
    assert job["status"] == "failed"
    assert not store.list("benchmark_result")


def test_managed_timeout_is_recorded_as_timeout(fixture, monkeypatch):
    import httpx

    store, _, _, state, spec = fixture
    spec["adapters"] = []
    experiment = store.call("benchmark_freeze", spec)
    store.call("benchmark_launch", {"id": experiment["id"]})

    def expire(*_, **__):
        raise httpx.ReadTimeout("engine did not respond")

    monkeypatch.setitem(
        sys.modules,
        "lorafactory.engines",
        SimpleNamespace(server_binding=lambda *_: state["binding"], infer=expire),
    )
    job = run_queued(store)
    assert job["status"] == "succeeded"
    from scripts._fixture_approvals import review_store_outputs

    review_store_outputs(store, [job["id"]], "benchmark", 1)
    (trial,) = store.list("benchmark_result")
    assert trial["results"][0]["status"] == "timeout"
