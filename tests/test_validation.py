"""Optional real CPU validation and independent kit scheduling."""

from lorafactory.catalog import Catalog
from lorafactory.ml_cli import fixture
from lorafactory.runner import run_once
from lorafactory.store import Store
from scripts._fixture_approvals import review_store_outputs


def test_validation_selection_and_chain(tmp_path):
    import json

    s = Store(tmp_path)
    fixture(s.imports / "model")
    base = Catalog(s).import_local(str(s.imports / "model"), "model")
    file = s.imports / "samples.jsonl"
    file.write_text(
        "\n".join(
            json.dumps(dict(prompt="question " + word, completion="yes"))
            for word in ["one", "two", "three", "hello"]
        )
    )
    params = {"dataset_id": Catalog(s).import_local(str(file), "dataset")["id"]}
    data = s.call(
        "data_prepare",
        dict(
            params,
            expected_digest=s.call("data_inspect", params)["digest"],
            validation_fraction=0.25,
        ),
    )["data"]
    tokens = s.call("data_tokens", {"data_id": data["id"], "base_id": base["id"]})
    assert tokens["supervised"] == 2 and not tokens["tokens"][0]["loss"]
    mix = s.call("mix_create", {"items": [{"data_id": data["id"]}], "draws": 4})["mix"]
    options = dict(
        mix_id=mix["id"],
        target_ids=[base["id"]],
        prepare_kit=True,
        authorised_retention=True,
        kit_settings={"synthetic_count": 1},
        preset=dict(
            trainer="cpu_reference", selection="best_validation", steps=3, save_steps=1
        ),
    )
    plan = s.call("factory_preview", options)["plan"]
    s.call("factory_launch", dict(options, expected_digest=plan["digest"]))
    job = run_once(s)
    assert job["status"] == "succeeded", job
    training = job["result"]["training"]
    assert len(training["validation"]) == 3
    assert (
        training["selected_step"]
        == min(training["validation"], key=lambda x: x["validation_loss"])["step"]
    )
    assert run_once(s) is None
    child = s.job(job["result"]["kit_job_id"])
    assert child["parent"] == job["id"] and child["status"] == "blocked"
    assert "approval" in child["message"]
    asset = job["result"]["asset"]
    review_store_outputs(s, [job["id"]], "adapter", 1)
    child = run_once(s)
    assert child["parent"] == job["id"] and child["status"] == "failed"
    assert "synthetic_count" in child["error"]
    assert s.job(job["id"])["status"] == "succeeded"
    Catalog(s).resolve_verified(asset["id"], asset["revision"])
