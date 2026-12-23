"""Real frozen int8 GPT-2 training on isolated tiny CPU fixtures."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("transformers")

from lorafactory.catalog import manifest
from lorafactory.ml_cli import fixture, infer, train
from lorafactory.presets import compile_preset, inspect_target
from lorafactory.quant_sft import Int8GPT2, dequantize, quantize
from lorafactory.torch_gpt2 import GPT2TorchEngine


def test_symmetric_int8_roundtrip_and_validation():
    import torch

    values = torch.tensor([[1.0, 0.0, -2.0], [-0.5, 0.0, 0.2], [0.1, 0.0, 1.0]])
    q, scale = quantize(values)
    assert q.dtype == torch.int8
    assert (
        torch.max(torch.abs(dequantize(q, scale) - values))
        <= torch.max(scale) / 2 + 1e-6
    )
    assert (q[:, 1] == 0).all()
    with pytest.raises(ValueError):
        quantize(torch.tensor([[float("nan")]]))
    with pytest.raises(ValueError, match="supports only"):
        compile_preset(
            {
                "trainer": "cpu_reference",
                "quantization": "cpu_int8_weight_only",
                "target_modules": ["c_proj"],
            }
        )
    with pytest.raises(ValueError, match="quantization"):
        compile_preset({"quantization": "int4"})


def test_real_int8_training_and_exact_checkpoint_resume(tmp_path):
    import torch

    base = tmp_path / "base"
    fixture(base)
    preset = compile_preset(
        {
            "trainer": "cpu_reference",
            "quantization": "cpu_int8_weight_only",
            "steps": 2,
            "save_steps": 1,
            "rank": 2,
            "alpha": 4,
            "learning_rate": 0.01,
        }
    )
    reasons = []
    inspection = inspect_target(base, preset, reasons)
    assert not reasons
    assert inspection["quantization"]["compute"] == "CPU float32"
    quantized = Int8GPT2(base, preset)
    assert quantized.quant and all(
        q.dtype == torch.int8 for q, _ in quantized.quant.values()
    )
    assert not any(k in quantized.full for k in quantized.quant)
    ids = [4, 5, 6]
    baseline = GPT2TorchEngine(base).logits(ids)
    with torch.no_grad():
        before = quantized.logits(ids)[0, -1]
    torch.testing.assert_close(before, baseline, atol=0.003, rtol=0.03)
    config = {
        "base": str(base),
        "output": str(tmp_path / "first" / "adapter"),
        "rows": [{"prompt": "question", "completion": "answer"}],
        "preset": preset,
    }
    result = train(config)
    assert result["quantization"]["stored_dtype"] == "int8"
    assert result["quantization"]["matrix_count"] == 8
    assert result["load_check"]["active_adapter"]
    assert len(result["losses"]) == 2
    checkpoint = next((tmp_path / "first" / "checkpoints").glob("1-*"))
    resumed_config = {
        **config,
        "output": str(tmp_path / "resumed" / "adapter"),
        "recovery": {
            "mode": "exact",
            "path": str(checkpoint),
            "digest": manifest(checkpoint)["digest"],
        },
    }
    resumed = train(resumed_config)
    assert resumed["losses"] == result["losses"]
    first = infer(str(base), "question", config["output"], 1)
    second = infer(str(base), "question", resumed_config["output"], 1)
    assert first["logits"] == second["logits"]
    unadapted = infer(str(base), "question", None, 1)
    assert max(abs(a - b) for a, b in zip(first["logits"], unadapted["logits"])) > 1e-6

    # Exercise the frozen plan and subprocess through the same service as UI.
    import json

    from lorafactory.catalog import Catalog
    from lorafactory.runner import run_once
    from lorafactory.store import Store

    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(
        json.dumps({"prompt": "question", "completion": "answer"}) + "\n"
    )
    store = Store(tmp_path / "application")
    catalog = Catalog(store)
    base_asset = catalog.import_local(str(base), "model")
    dataset_asset = catalog.import_local(str(dataset), "dataset")
    inspected = store.call("data_inspect", {"dataset_id": dataset_asset["id"]})
    prepared = store.call(
        "data_prepare",
        {"dataset_id": dataset_asset["id"], "expected_digest": inspected["digest"]},
    )["data"]
    mix = store.call(
        "mix_create", {"items": [{"data_id": prepared["id"], "weight": 1}], "draws": 1}
    )["mix"]
    request = {
        "method": "direct_sft",
        "target_ids": [base_asset["id"]],
        "mix_id": mix["id"],
        "preset": preset,
    }
    plan = store.call("factory_preview", request)["plan"]
    assert plan["rows"][0]["eligible"], plan["rows"][0]["reasons"]
    job = store.call("factory_launch", {**request, "expected_digest": plan["digest"]})[
        "jobs"
    ][0]
    completed = run_once(store)
    assert completed["id"] == job["id"] and completed["status"] == "succeeded", (
        completed
    )
    assert completed["result"]["training"]["quantization"]["stored_dtype"] == "int8"
    assert (
        completed["result"]["asset"]["metadata"]["target_base_id"] == base_asset["id"]
    )
