"""Real local PEFT projection. Run with the ml extra and no network."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")
pytest.importorskip("safetensors")

from lorafactory.cross_connector import execute, preview
from lorafactory.ml_cli import fixture, train


def test_project_real_peft_adapter_and_reload(tmp_path):
    import numpy as np
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM

    source, target, adapter, output = (
        tmp_path / n for n in ("source", "target", "adapter", "out")
    )
    fixture(source)
    fixture(target)
    # Produce two distinct local weight sets with the same architecture.
    target_model = AutoModelForCausalLM.from_pretrained(target, local_files_only=True)
    with torch.no_grad():
        target_model.transformer.h[0].attn.c_attn.weight[0, 0] += 0.01
    target_model.save_pretrained(target, safe_serialization=True)
    del target_model
    trained = train(
        {
            "base": str(source),
            "output": str(adapter),
            "rows": [{"prompt": "question", "completion": "answer"}],
            "preset": {"steps": 1, "rank": 2, "alpha": 4, "target_modules": ["c_attn"]},
        }
    )
    assert trained["load_check"]["active_adapter"]
    mapping = [
        {
            "source": f"transformer.h.{i}.attn.c_attn",
            "target": f"transformer.h.{i}.attn.c_attn",
        }
        for i in range(2)
    ]
    with pytest.raises(ValueError, match="mapped exactly once"):
        preview(source, target, adapter, mapping[:1], 2, 2)
    plan = preview(source, target, adapter, mapping, 2, 2)
    assert plan["mapping_coverage"] == 2
    assert not plan["training_data_required"]
    result = execute(source, target, adapter, mapping, 2, 2, output)
    assert result["load_check"]["loaded"]
    assert result["load_check"]["max_logit_difference"] < 1e-5
    assert len(result["modules"]) == 2
    assert (output / "adapter_model.safetensors").exists()
    control = AutoModelForCausalLM.from_pretrained(target, local_files_only=True).eval()
    with torch.no_grad():
        baseline = control(input_ids=torch.tensor([[4, 5]])).logits
    adapted = PeftModel.from_pretrained(control, output).eval()
    with torch.no_grad():
        changed = adapted(input_ids=torch.tensor([[4, 5]])).logits
    assert (baseline - changed).abs().max().item() > 1e-8

    # Exercise the same projection through the durable application queue.
    from lorafactory.catalog import Catalog
    from lorafactory.runner import run_once
    from lorafactory.store import Store

    store = Store(tmp_path / "data")
    catalog = Catalog(store)
    source_asset = catalog.import_local(str(source), "model")
    target_asset = catalog.import_local(str(target), "model")
    adapter_asset = catalog.import_local(str(adapter), "adapter")
    params = {
        "method": "cross_lora",
        "source_base_id": source_asset["id"],
        "source_adapter_id": adapter_asset["id"],
        "target_ids": [target_asset["id"]],
        "cross_mapping": mapping,
        "preset": {"decomposition_rank": 2, "export_rank": 2},
    }
    plan = store.call("factory_preview", params)["plan"]
    assert plan["rows"][0]["eligible"], plan["rows"][0]["reasons"]
    assert store.jobs() == []
    job = store.call("factory_launch", {**params, "expected_digest": plan["digest"]})[
        "jobs"
    ][0]
    finished = run_once(store)
    assert finished["status"] == "succeeded", finished
    assert finished["id"] == job["id"]
    result_asset = finished["result"]["asset"]
    assert result_asset["metadata"]["production_method"] == "cross_lora"
    assert (
        result_asset["metadata"]["source_adapter_digest"]
        == adapter_asset["manifest_digest"]
    )
    assert (
        result_asset["metadata"]["target_base_digest"]
        == target_asset["manifest_digest"]
    )
    assert result_asset["metadata"]["training_checkpoint"] is None

    # An explicitly supplied head-preserving basis maps GPT-2 widths 32 to
    # 48. Q, K and V receive the same map, with no cross-head mixing.
    from transformers import GPT2Config, GPT2LMHeadModel

    wide = tmp_path / "target-wide"
    fixture(wide)
    wide_model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=27,
            n_positions=64,
            n_ctx=64,
            n_embd=48,
            n_layer=2,
            n_head=2,
            bos_token_id=2,
            eos_token_id=3,
            pad_token_id=0,
        )
    )
    wide_model.save_pretrained(wide, safe_serialization=True)
    del wide_model
    rng = np.random.default_rng(7)
    coordinate_map = np.zeros((48, 32))
    for head in range(2):
        coordinate_map[head * 24 : (head + 1) * 24, head * 16 : (head + 1) * 16] = (
            np.linalg.qr(rng.normal(size=(24, 16)))[0]
        )
    qkv_map = np.kron(np.eye(3), coordinate_map)
    wide_mapping = [
        dict(
            item,
            mapping_id="fixture-gpt2-32-to-48-head-bases-v1",
            row_map=qkv_map.tolist(),
            column_map=coordinate_map.tolist(),
        )
        for item in mapping
    ]
    with pytest.raises(ValueError, match="requires named numeric"):
        preview(source, wide, adapter, mapping, 2, 2)
    wide_plan = preview(source, wide, adapter, wide_mapping, 2, 2)
    assert wide_plan["mapping"][0]["target_shape"] == [144, 48]
    projected = execute(
        source, wide, adapter, wide_mapping, 2, 2, tmp_path / "wide-output"
    )
    assert projected["load_check"]["loaded"]
    assert "extension" in projected["modules"][0]["algorithm"]
    wide_asset = catalog.import_local(str(wide), "model")
    wide_params = {
        **params,
        "target_ids": [wide_asset["id"]],
        "cross_mapping": wide_mapping,
    }
    wide_frozen = store.call("factory_preview", wide_params)["plan"]
    assert wide_frozen["rows"][0]["eligible"], wide_frozen["rows"][0]["reasons"]
    wide_job = store.call(
        "factory_launch", {**wide_params, "expected_digest": wide_frozen["digest"]}
    )["jobs"][0]
    wide_finished = run_once(store)
    assert (
        wide_finished["id"] == wide_job["id"] and wide_finished["status"] == "succeeded"
    ), wide_finished
    assert wide_finished["result"]["projection"]["load_check"]["loaded"]
