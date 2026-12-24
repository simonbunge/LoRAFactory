"""Real Cross-LoRA and Trans-LoRA execution on a separate worker workspace.

The source, target and adapter are tiny random CPU fixtures generated offline.
A TestClient transports the worker protocol between independent databases.
"""

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from lorafactory.catalog import Catalog, manifest
from lorafactory.main import create_app
from lorafactory.store import Store
from lorafactory.workers import poll
from scripts._fixture_approvals import review_store_outputs


@pytest.fixture
def transfer(request, monkeypatch, tmp_path):
    if not (request.config.getoption("--with-ml") or os.getenv("LF_TEST_ML") == "1"):
        pytest.skip("Run with --with-ml for the real CPU transfer fixture")
    for module in ("torch", "transformers", "peft", "safetensors", "tokenizers"):
        pytest.importorskip(module)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "false")
    monkeypatch.setenv("LORAFACTORY_WORKERS", json.dumps({"cpu": "test-token"}))
    import torch
    from transformers import AutoModelForCausalLM

    from lorafactory.ml_cli import fixture, train

    app = create_app(tmp_path / "centre", schedule=False)
    centre = app.state.store
    worker = Store(tmp_path / "worker")
    source_path, target_path = tmp_path / "source", tmp_path / "target"
    fixture(source_path)
    fixture(target_path)
    model = AutoModelForCausalLM.from_pretrained(target_path, local_files_only=True)
    with torch.no_grad():
        model.transformer.h[0].attn.c_attn.weight[0, 0] += 0.1
    model.save_pretrained(target_path, safe_serialization=True)
    del model
    adapter_path = tmp_path / "source-adapter"
    result = train(
        {
            "base": str(source_path),
            "output": str(adapter_path),
            "rows": [{"prompt": "question", "completion": "answer"}],
            "preset": {
                "steps": 1,
                "rank": 2,
                "alpha": 4,
                "target_modules": ["c_attn"],
            },
        }
    )
    assert result["load_check"]["active_adapter"]
    catalog = Catalog(centre)
    source = catalog.import_local(str(source_path), "model", name="Source")
    target = catalog.import_local(str(target_path), "model", name="Target")
    adapter = catalog.import_local(
        str(adapter_path),
        "adapter",
        name="Source adapter",
        metadata={"target_base_id": source["id"]},
    )
    data_file = centre.imports / "data.jsonl"
    data_file.write_text(
        "\n".join(
            json.dumps({"prompt": f"question : {x}", "completion": "answer : yes"})
            for x in ("hello", "world", "blue", "red", "yes", "no")
        ),
        encoding="utf-8",
    )
    data_asset = catalog.import_local(str(data_file), "dataset")
    data_args = {"dataset_id": data_asset["id"]}
    data = centre.command(
        "data_prepare",
        {
            **data_args,
            "expected_digest": centre.command("data_inspect", data_args)["digest"],
        },
    )["data"]
    with TestClient(app, base_url="http://localhost:8790") as client:
        client.headers["Authorization"] = "Bearer test-token"
        assert not poll(client, "cpu", worker)

        def execute(operation, params):
            payload = {"worker_id": "cpu", "operation": operation, "params": params}
            review = centre.command("remote_preview", payload)
            assert review["eligible"], review
            submitted = centre.command(
                "remote_execute", {**payload, "digest": review["digest"]}
            )
            assert poll(client, "cpu", worker), submitted
            completed = centre.job(submitted["id"])
            assert completed["status"] == "succeeded", completed
            result = completed["result"]
            assert not result.get("error"), result
            if operation == "factory_launch":
                review_store_outputs(centre, [submitted["id"]], "adapter", 1)
            return result

        yield centre, worker, catalog, source, target, adapter, data, execute


def test_remote_cross_lora_projects_without_training_checkpoint(transfer):
    centre, worker, catalog, source, target, adapter, _, execute = transfer
    mappings = [
        {
            "source": f"transformer.h.{i}.attn.c_attn",
            "target": f"transformer.h.{i}.attn.c_attn",
        }
        for i in range(2)
    ]
    params = {
        "method": "cross_lora",
        "source_base_id": source["id"],
        "source_adapter_id": adapter["id"],
        "target_ids": [target["id"]],
        "cross_mapping": mappings,
        "preset": {"decomposition_rank": 2, "export_rank": 2},
    }
    plan = execute("factory_preview", params)["response"]["plan"]
    assert plan["rows"][0]["eligible"], plan
    output = execute("factory_launch", {**params, "expected_digest": plan["digest"]})
    assert len(output["assets"]) == 1 and not output["checkpoints"], output
    created = catalog.get_asset(output["assets"][0]["id"])
    assert created["metadata"]["production_method"] == "cross_lora"
    assert created["metadata"]["target_base_digest"] == target["manifest_digest"]
    assert created["metadata"]["source_adapter_digest"] == adapter["manifest_digest"]
    assert created["metadata"]["training_checkpoint"] is None
    resolved = catalog.resolve_verified(created["id"], created["manifest_digest"])
    path = Path(resolved["path"])
    assert path.is_relative_to(centre.root) and not path.is_relative_to(worker.root)
    assert manifest(path)["digest"] == created["manifest_digest"]
    assert (path / "adapter_model.safetensors").is_file()


def test_remote_trans_lora_trains_discriminator_and_target_adapter(transfer):
    centre, worker, catalog, source, target, adapter, data, execute = transfer
    kit_params = {
        "data_id": data["id"],
        "source_base_id": source["id"],
        "source_adapter_id": adapter["id"],
        "authorised_retention": True,
        "settings": {"demonstrations": 3, "synthetic_count": 20, "max_new_tokens": 8},
    }
    kit_plan = execute("trans_kit_preview", kit_params)["response"]["plan"]
    kit_job = execute(
        "trans_kit_prepare", {**kit_params, "expected_digest": kit_plan["digest"]}
    )
    assert kit_job["children"] and all(
        row["status"] == "succeeded" for row in kit_job["children"]
    ), kit_job
    kits = centre.list("transfer_kit")
    assert len(kits) == 1 and kits[0]["discriminator"]
    params = {
        "method": "trans_lora",
        "kit_id": kits[0]["id"],
        "target_ids": [target["id"]],
        "settings": {
            "desired": 2,
            "budget": 24,
            "max_new_tokens": 8,
            "threshold": 0.00001,
            "allow_truncated_teacher": True,
        },
        "preset": {"trainer": "cpu_reference", "steps": 2, "save_steps": 1},
    }
    plan = execute("factory_preview", params)["response"]["plan"]
    assert len(plan["targets"]) == 1, plan
    result = execute("factory_launch", {**params, "expected_digest": plan["digest"]})
    assert len(result["assets"]) == 1 and result["checkpoints"], result
    target_adapter = catalog.get_asset(result["assets"][0]["id"])
    assert target_adapter["metadata"]["production_method"] == "trans_lora"
    assert target_adapter["metadata"]["target_base_digest"] == target["manifest_digest"]
    resolved = catalog.resolve_verified(
        target_adapter["id"], target_adapter["manifest_digest"]
    )
    path = Path(resolved["path"])
    assert path.is_relative_to(centre.root) and not path.is_relative_to(worker.root)
    assert manifest(path)["digest"] == target_adapter["manifest_digest"]
    assert (path / "adapter_model.safetensors").is_file()
    assert all(
        manifest(row["path"])["digest"] == row["digest"]
        for row in result["checkpoints"]
    )
