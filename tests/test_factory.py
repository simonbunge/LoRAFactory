import json

import pytest

from lorafactory.catalog import Catalog
from lorafactory.factory import handle
from lorafactory.store import Store


@pytest.fixture
def environment(tmp_path):
    store = Store(tmp_path / "data")
    dataset = store.imports / "examples.jsonl"
    dataset.write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"prompt": "question one", "completion": "yes"},
                {"prompt": "question two", "completion": "no"},
                {"prompt": "", "completion": "invalid"},
            ]
        )
    )
    model = store.imports / "base"
    model.mkdir()
    (model / "config.json").write_text("{}")
    import numpy
    from safetensors.numpy import save_file

    save_file(
        {"h.0.c_attn.weight": numpy.zeros((8, 24), dtype="float32")},
        model / "model.safetensors",
    )
    catalog = Catalog(store)
    ds = catalog.import_local(str(dataset), "dataset")
    base = catalog.import_local(str(model), "model")
    return store, ds, base


def test_preparation_requires_explicit_drops_and_freezes_groups(environment):
    store, ds, _ = environment
    params = {"dataset_id": ds["id"], "validation_fraction": 0.5, "seed": 5}
    inspection = handle(store, "data_inspect", params)
    assert inspection["inspection"]["valid_count"] == 2
    assert inspection["inspection"]["rejected"][0]["row"] == 2
    params["expected_digest"] = inspection["digest"]
    with pytest.raises(ValueError, match="drop_invalid"):
        handle(store, "data_prepare", params)
    prepared = handle(store, "data_prepare", {**params, "drop_invalid": True})["data"]
    assert len(prepared["train"]) == len(prepared["validation"]) == 1
    assert prepared["train"][0]["hash"] != prepared["validation"][0]["hash"]
    assert len(store.list("prepared_data")) == 1


def test_factory_preview_is_pure_and_requires_missing_discriminator(environment):
    store, ds, base = environment
    params = {"method": "trans_lora", "target_ids": [base["id"]]}
    result = handle(store, "factory_preview", params)["plan"]
    assert not result["rows"][0]["eligible"]
    assert "discriminator" in result["rows"][0]["reasons"][0]
    assert store.jobs() == []
    assert store.list("specialist") == []


def test_batch_plan_and_stale_digest(environment, monkeypatch):
    # The plan is inspected and queued only. No ML environment is required here.
    monkeypatch.setattr("lorafactory.presets.version", lambda name: "fixture")
    store, ds, base = environment
    params = {"dataset_id": ds["id"]}
    inspect = handle(store, "data_inspect", params)
    data = handle(
        store,
        "data_prepare",
        {**params, "expected_digest": inspect["digest"], "drop_invalid": True},
    )["data"]
    mix = handle(
        store,
        "mix_create",
        {"items": [{"data_id": data["id"], "weight": 2}], "draws": 3},
    )["mix"]
    spec = handle(store, "specialist_create", {"mix_id": mix["id"]})["specialist"]
    params = {
        "target_ids": [base["id"]],
        "specialist_id": spec["id"],
        "preset": {"trainer": "cpu_reference"},
    }
    plan = handle(store, "factory_preview", params)["plan"]
    assert plan["method"] == "direct_sft" and plan["rows"][0]["eligible"]
    with pytest.raises(ValueError, match="changed"):
        handle(
            store,
            "factory_launch",
            {
                **params,
                "preset": {"trainer": "cpu_reference", "steps": 2},
                "expected_digest": plan["digest"],
            },
        )
    launched = handle(
        store, "factory_launch", {**params, "expected_digest": plan["digest"]}
    )
    assert len(launched["jobs"]) == 1
    assert len(store.jobs()) == 1


def test_discriminator_training_and_budget_shortfall(monkeypatch, tmp_path):
    from lorafactory import trans

    model, evidence = trans.train_discriminator(
        [
            "medical clinic patient",
            "medical clinic appointment",
            "medical patient visit",
        ],
        ["music guitar rhythm", "music guitar chord", "guitar rhythm song"],
        seed=7,
    )
    assert evidence["validation_count"] == 2
    assert trans.score(model, "medical clinic") > trans.score(model, "music guitar")
    kit = {
        "demonstrations": [{"prompt": "medical", "completion": "patient"}],
        "discriminator": model,
        "decision_rule": {"threshold": 0.5},
    }
    monkeypatch.setattr(
        trans,
        "model_call",
        lambda *args, **kwargs: {
            "outputs": [
                {"text": "music guitar", "tokens": 2},
                {"text": "music guitar", "tokens": 2},
            ]
        },
    )
    result = trans.generate(
        tmp_path, "fixture", kit, {"desired": 2, "budget": 2}, set()
    )
    assert result["shortfall"] == 2
    assert [x["reason"] for x in result["records"]] == [
        "discriminator_rejected",
        "duplicate",
    ]


def test_cached_stage_reuses_verified_output_and_detects_tampering(tmp_path):
    from lorafactory import trans

    calls = []

    def compute():
        calls.append(True)
        return {"rows": [1, 2]}

    assert trans._cached(tmp_path, "sample", {"seed": 1}, compute) == {"rows": [1, 2]}
    assert trans._cached(tmp_path, "sample", {"seed": 1}, compute) == {"rows": [1, 2]}
    assert len(calls) == 1
    cache = tmp_path / "sample.json"
    contents = json.loads(cache.read_text())
    contents["result"]["rows"].append(3)
    cache.write_text(json.dumps(contents))
    assert trans._cached(tmp_path, "sample", {"seed": 1}, compute) == {"rows": [1, 2]}
    assert len(calls) == 2


def test_imported_kit_requires_independent_validation_and_matching_teacher(environment):
    from lorafactory import trans

    store, _, base = environment
    adapter_file = store.imports / "adapter"
    adapter_file.mkdir()
    (adapter_file / "adapter_config.json").write_text("{}")
    adapter = Catalog(store).import_local(str(adapter_file), "adapter")
    kit = {
        "source": {"id": base["id"], "digest": base["manifest_digest"]},
        "adapter": {"id": adapter["id"], "digest": adapter["manifest_digest"]},
        "discriminator": {
            "algorithm": "logistic_bag_of_words_v1",
            "weights": {"task": 2.0, "other": -2.0},
            "bias": 0.0,
        },
        "demonstrations": [{"prompt": "task", "completion": "yes"}],
        "decision_rule": {"threshold": 0.5},
        "validation": {"accuracy": 1},
        "forbidden_hashes": ["x"],
        "status": "verified",
    }
    path = store.imports / "kit.json"
    path.write_text(json.dumps({"version": 1, "kit": kit}))
    args = {
        "path": str(path),
        "source_base_id": base["id"],
        "source_adapter_id": adapter["id"],
        "authorised_retention": True,
        "validation_cases": [
            {"text": "task", "expected": 1},
            {"text": "other", "expected": 0},
        ],
    }
    plan = trans.handle(store, "trans_kit_import_preview", args)["plan"]
    assert plan["independent_validation"]["accuracy"] == 1
    with pytest.raises(ValueError, match="changed"):
        trans.handle(store, "trans_kit_import", {**args, "expected_digest": "wrong"})
    imported = trans.handle(
        store, "trans_kit_import", {**args, "expected_digest": plan["digest"]}
    )["kit"]
    assert imported["status"] == "verified" and imported["origin"] == "imported"
    exported = trans.handle(store, "trans_kit_export", {"kit_id": imported["id"]})
    assert exported["kit"]["source"]["digest"] == base["manifest_digest"]


def test_teacher_truncation_requires_explicit_choice(monkeypatch, tmp_path):
    from lorafactory import trans

    monkeypatch.setattr(
        trans,
        "model_call",
        lambda *args, **kwargs: {
            "active_adapter": "adapter",
            "outputs": [{"text": "partial answer", "tokens": 2, "truncated": True}],
        },
    )
    default = trans.label(tmp_path, "base", "adapter", ["prompt"], {})
    assert default["rows"] == [] and len(default["truncated"]) == 1
    assert "token limit" in default["rejected"][0]["reason"]
    selected = trans.label(
        tmp_path, "base", "adapter", ["prompt"], {"allow_truncated_teacher": True}
    )
    assert selected["rows"][0]["teacher_truncated"] is True


def test_seed_grid_and_kit_permission(environment, monkeypatch):
    monkeypatch.setattr("lorafactory.presets.version", lambda name: "fixture")
    s, ds, base = environment
    p = {"dataset_id": ds["id"]}
    data = s.call(
        "data_prepare",
        dict(p, expected_digest=s.call("data_inspect", p)["digest"], drop_invalid=True),
    )["data"]
    mix = s.call("mix_create", {"items": [{"data_id": data["id"]}]})["mix"]
    request = dict(
        target_ids=[base["id"]],
        mix_id=mix["id"],
        preset={"trainer": "cpu_reference"},
        variations=[{"rank": 2}, {"rank": 4}],
        seeds=[11, 12],
        prepare_kit=True,
    )
    plan = s.call("factory_preview", request)["plan"]
    assert len(plan["rows"]) == 4 and not any(row["eligible"] for row in plan["rows"])
    request["authorised_retention"] = True
    plan = s.call("factory_preview", request)["plan"]
    assert len(plan["rows"]) == 4 and not s.jobs()
    batch = s.call("factory_launch", dict(request, expected_digest=plan["digest"]))
    assert len(batch["jobs"]) == 4
    assert {j["payload"]["batch_id"] for j in batch["jobs"]} == {batch["batch_id"]}


def test_transfer_excludes_known_benchmark_prompt(monkeypatch, tmp_path):
    from lorafactory import trans

    model = {"bias": 2.0, "weights": {}, "algorithm": "logistic_bag_of_words_v1"}
    kit = {
        "demonstrations": [{"prompt": "source", "completion": "answer"}],
        "discriminator": model,
        "decision_rule": {"threshold": 0.5},
    }
    monkeypatch.setattr(
        trans,
        "model_call",
        lambda *args, **kwargs: {
            "outputs": [
                {"text": "benchmark prompt", "tokens": 2},
                {"text": "new prompt", "tokens": 2},
            ]
        },
    )
    result = trans.generate(
        tmp_path,
        "fixture",
        kit,
        {"desired": 1, "budget": 2},
        {trans.fingerprint("benchmark prompt")},
    )
    assert result["records"][0]["reason"] == "overlap"
    assert result["accepted"] == ["new prompt"]


def test_transfer_freezes_benchmark_workload_hashes(environment, monkeypatch):
    from lorafactory import presets, trans

    store, _, base = environment
    source = {"id": "source", "digest": "source-hash"}
    adapter = {"id": "adapter", "digest": "adapter-hash"}
    kit = store.put(
        "transfer_kit",
        {
            "status": "verified",
            "discriminator": {"algorithm": "logistic_bag_of_words_v1"},
            "source": source,
            "adapter": adapter,
            "digest": "kit-hash",
            "decision_rule": {"threshold": 0.5},
        },
    )

    def asset(_store, ident, _kind):
        return (
            {"source": source, "adapter": adapter}.get(
                ident, {"id": ident, "digest": "target-hash"}
            ),
            "/tmp",
        )

    monkeypatch.setattr(trans, "_asset", asset)
    monkeypatch.setattr(presets, "inspect_target", lambda *_: {})
    workload = store.put(
        "benchmark_workload", {"cases": [{"id": "one", "prompt": "held-out"}]}
    )
    params = {
        "kit_id": kit["id"],
        "target_ids": [base["id"]],
        "preset": {"trainer": "cpu_reference"},
    }
    before = trans.transfer_preview(store, params)
    assert before["benchmark_workloads"][0]["prompt_hashes"] == [
        trans.fingerprint("held-out")
    ]
    store.put(
        "benchmark_workload",
        {"cases": [{"id": "one", "prompt": "changed"}]},
        id=workload["id"],
    )
    after = trans.transfer_preview(store, params)
    assert before["digest"] != after["digest"]
