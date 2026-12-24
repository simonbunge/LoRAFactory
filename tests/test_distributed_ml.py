"""Run a real CPU training and comparison through remote workspaces.

No model weights or datasets are downloaded. The coordinator and worker use
separate SQLite databases and exchange their inputs and outputs over the worker
API through FastAPI's in-process HTTP transport.
"""

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from lorafactory import device_auth
from lorafactory.catalog import Catalog, manifest
from lorafactory.main import create_app
from lorafactory.store import Store
from lorafactory.workers import poll
from scripts._fixture_approvals import review_fixture_outputs, review_store_outputs


@pytest.fixture
def real_ml(request, monkeypatch, tmp_path):
    if not (request.config.getoption("--with-ml") or os.getenv("LF_TEST_ML") == "1"):
        pytest.skip("Run with --with-ml for the real local CPU fixture")
    for module in ("torch", "transformers", "peft", "safetensors", "tokenizers"):
        pytest.importorskip(module)
    # Isolate every model and tokenizer cache for both the worker and children.
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")


def test_remote_cpu_training_artifact_checkpoints_and_paired_benchmark(
    real_ml, tmp_path, monkeypatch
):
    from lorafactory.ml_cli import fixture

    identity = "tiny-cpu"
    monkeypatch.delenv("LORAFACTORY_WORKERS", raising=False)
    monkeypatch.setattr(device_auth, "INTERVAL", 0)
    app = create_app(tmp_path / "centre", schedule=False)
    centre = app.state.store
    contributor = centre.command("user_save", {"name": "Worker contributor"})
    other_user = centre.command("user_save", {"name": "Other contributor"})
    member_token = centre.command("account_issue", {"id": contributor["id"]})["token"]
    other_token = centre.command("account_issue", {"id": other_user["id"]})["token"]
    member_portal = create_app(tmp_path / "centre", schedule=False, portal=True)
    other_portal = create_app(tmp_path / "centre", schedule=False, portal=True)
    worker = Store(tmp_path / "worker")
    assert centre.path != worker.path
    model_dir = centre.imports / "base"
    fixture(model_dir)
    catalog = Catalog(centre)
    base = catalog.import_local(str(model_dir), "model", name="Synthetic GPT-2")
    dataset = centre.imports / "training.jsonl"
    dataset.write_text(
        "\n".join(
            json.dumps({"prompt": "question " + word, "completion": answer})
            for word, answer in (("one", "yes"), ("two", "no"), ("three", "yes"))
        ),
        encoding="utf-8",
    )
    dataset_asset = catalog.import_local(str(dataset), "dataset")
    selection = {"dataset_id": dataset_asset["id"]}
    inspected = centre.command("data_inspect", selection)
    prepared = centre.command(
        "data_prepare", {**selection, "expected_digest": inspected["digest"]}
    )["data"]
    mix = centre.command(
        "mix_create", {"items": [{"data_id": prepared["id"]}], "draws": 3}
    )["mix"]
    specialist = centre.command(
        "specialist_create", {"name": "Remote fixture", "mix_id": mix["id"]}
    )["specialist"]

    with (
        TestClient(app, base_url="http://localhost:8790") as client,
        TestClient(member_portal, base_url="http://localhost:8800") as member,
        TestClient(other_portal, base_url="http://localhost:8800") as other,
    ):
        assert (
            member.post("/account/login", json={"token": member_token}).json()["id"]
            == contributor["id"]
        )
        assert (
            other.post("/account/login", json={"token": other_token}).json()["id"]
            == other_user["id"]
        )

        class ApprovingClient:
            base_url = client.base_url

            def post(self, path, json, headers):
                response = client.post(path, json=json, headers=headers)
                if path == "/device/authorize":
                    response.raise_for_status()
                    code = response.json()["user_code"]
                    reviewed = centre.command("device_review", {"code": code})
                    assert reviewed["identity"] == identity
                    centre.command(
                        "device_approve", {"code": code, "user_id": contributor["id"]}
                    )
                return response

        token = device_auth.enroll(ApprovingClient(), identity, worker.root)
        assert (
            device_auth.load_token(worker.root, identity, str(client.base_url)) == token
        )
        client.headers["Authorization"] = "Bearer " + token
        assert poll(client, identity, worker) is False

        def user_call(action, params):
            response = member.post("/api/" + action, json=params)
            assert response.is_success, (action, response.status_code, response.text)
            return response.json()

        def execute(operation, params):
            request = dict(worker_id=identity, operation=operation, params=params)
            review = user_call("remote_preview", request)
            assert review["eligible"], review
            assert other.post("/api/remote_preview", json=request).status_code == 403
            queued = user_call(
                "remote_execute", {**request, "digest": review["digest"]}
            )
            assert poll(client, identity, worker), queued
            completed = user_call("job", {"id": queued["id"]})["job"]
            assert completed["actor"] == "user:" + contributor["id"]
            assert other.post("/api/job", json={"id": queued["id"]}).status_code in (
                400,
                403,
            )
            assert completed["status"] == "succeeded", completed
            result = completed["result"]
            assert not result.get("error"), result
            if operation == "factory_launch":
                pending = user_call(
                    "approval_list", {"status": "pending", "kind": "adapter"}
                )["items"]
                candidates = [row for row in pending if row["job_id"] == queued["id"]]
                assert len(candidates) == 1
                item = {"kind": "adapter", "output_id": candidates[0]["output_id"]}
                assert (
                    user_call("approval_get", item)["candidate"]["submitter"]
                    == completed["actor"]
                )
                assert not other.post("/api/approval_get", json=item).is_success
                assert (
                    member.post(
                        "/api/approval_decide",
                        json={"items": [item], "decision": "approved"},
                    ).status_code
                    == 403
                )
                assert result["assets"][0]["id"] == item["output_id"]
                with pytest.raises(ValueError, match="differ"):
                    review_fixture_outputs(
                        lambda action, params: centre.command(action, params),
                        [queued["id"]],
                        "adapter",
                        1,
                        ["0" * 32],
                    )
                assert (
                    user_call("approval_get", item)["candidate"]["status"] == "pending"
                )
                kit_id = result["children"][0]["result"]["kit_job_id"]
                assert not poll(client, identity, worker)
                held = user_call("job", {"id": kit_id})["job"]
                assert held["status"] == "blocked" and "approval" in held["message"]
                assert held["worker"] == identity and held["parent"] == queued["id"]
                assert (
                    held["payload"]["params"]["source_adapter_id"] == item["output_id"]
                )
                assert not worker.list("transfer_kit") and not centre.list(
                    "transfer_kit"
                )
                review_store_outputs(centre, [queued["id"]], "adapter", 1)
                assert poll(client, identity, worker)
                kit = user_call("job", {"id": kit_id})["job"]
                assert kit["status"] == "succeeded", kit["message"]
                assert (
                    centre.list("transfer_kit")[0]["adapter"]["id"] == item["output_id"]
                )
            if operation == "benchmark_launch":
                review_store_outputs(centre, [queued["id"]], "benchmark", 2)
            return result

        training = {
            "target_ids": [base["id"]],
            "specialist_id": specialist["id"],
            "prepare_kit": True,
            "authorised_retention": True,
            "kit_settings": {"demonstrations": 2, "synthetic_count": 20},
            "preset": {"trainer": "cpu_reference", "steps": 2, "save_steps": 1},
        }
        assert member.post("/api/factory_launch", json=training).status_code == 403
        plan = execute("factory_preview", training)["response"]["plan"]
        assert plan["rows"][0]["eligible"], plan
        trained = execute(
            "factory_launch", {**training, "expected_digest": plan["digest"]}
        )
        assert trained["children"] and all(
            row["status"] == "succeeded" for row in trained["children"]
        ), trained
        assert trained["assets"], trained
        assert trained["checkpoints"], trained
        adapters = [
            asset
            for asset in centre.call("catalog_list", {})["assets"]
            if asset["kind"] == "adapter"
        ]
        assert len(adapters) == 1
        adapter = catalog.get_asset(adapters[0]["id"])
        replica = catalog.resolve_verified(adapter["id"], adapter["manifest_digest"])
        assert Path(replica["path"]).is_relative_to(centre.root)
        assert manifest(replica["path"])["digest"] == adapter["manifest_digest"]
        assert (Path(replica["path"]) / "adapter_model.safetensors").is_file()
        assert all(
            item.get("digest") and item.get("step") for item in trained["checkpoints"]
        )
        assert all(
            Path(item["path"]).is_relative_to(centre.root)
            and manifest(item["path"])["digest"] == item["digest"]
            for item in trained["checkpoints"]
        )
        counts = centre.command("user_list", {})["users"]
        assert next(row for row in counts if row["id"] == contributor["id"])[
            "contributions"
        ] == {"training": 1, "benchmarking": 0}

        workload = centre.command(
            "benchmark_workload_create",
            {
                "name": "Remote fixture benchmark",
                "cases": [
                    {
                        "id": "one",
                        "prompt": "hello",
                        "expected": "yes",
                        "max_new_tokens": 2,
                    }
                ],
            },
        )
        execute(
            "benchmark_probe",
            {
                "base_id": base["id"],
                "adapter_id": adapter["id"],
                "engine_id": "transformers-local",
            },
        )
        spec = {
            "bases": [base["id"]],
            "adapters": [adapter["id"]],
            "workloads": [workload["id"]],
            "engines": ["transformers-local"],
            "repetitions": 1,
        }
        preview = execute("benchmark_preview", spec)["response"]
        assert preview["counts"]["trials"] == 2, preview
        assert preview["counts"]["excluded_cells"] == 0, preview
        experiment = execute(
            "benchmark_freeze",
            {**spec, "expected_manifest_hash": preview["manifest_hash"]},
        )["response"]
        benchmark = execute("benchmark_launch", {"id": experiment["id"]})
        assert len(benchmark["children"]) == 2, benchmark
        assert all(row["status"] == "succeeded" for row in benchmark["children"])
        assert (
            member.post(
                "/api/benchmark_launch", json={"id": experiment["id"]}
            ).status_code
            == 403
        )
        report = user_call("benchmark_comparison", {"id": experiment["id"]})
        assert len(report["facts"]) == 2
        assert report["comparison"]["count"] == 1
        counts = centre.command("user_list", {})["users"]
        assert next(row for row in counts if row["id"] == contributor["id"])[
            "contributions"
        ] == {"training": 1, "benchmarking": 2}
