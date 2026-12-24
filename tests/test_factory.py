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


@pytest.mark.parametrize("method", ["trans_lora", "cross_lora"])
def test_retired_factory_methods_are_rejected_without_side_effects(environment, method):
    store, _, base = environment
    with pytest.raises(ValueError, match="retired"):
        handle(store, "factory_preview", {"method": method, "target_ids": [base["id"]]})
    assert not store.jobs()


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


def test_sft_seed_grid_and_retired_followup(environment, monkeypatch):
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
    with pytest.raises(ValueError, match="retired"):
        s.call("factory_preview", request)
    del request["prepare_kit"]
    plan = s.call("factory_preview", request)["plan"]
    assert len(plan["rows"]) == 4 and not s.jobs()
    batch = s.call("factory_launch", dict(request, expected_digest=plan["digest"]))
    assert len(batch["jobs"]) == 4
    assert {j["payload"]["batch_id"] for j in batch["jobs"]} == {batch["batch_id"]}
