"""Independent loading and rejection tests using a local tiny PEFT adapter."""

import json
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from lorafactory.ml_cli import fixture, train
from lorafactory.verify_peft import verify


@pytest.fixture
def trained(tmp_path):
    base, adapter = tmp_path / "base", tmp_path / "adapter"
    fixture(base)
    config = {
        "base": str(base),
        "output": str(adapter),
        "rows": [{"prompt": "question", "completion": "answer"}],
        "preset": {
            "steps": 1,
            "rank": 2,
            "alpha": 4,
            "dropout": 0,
            "target_modules": ["c_attn"],
            "max_length": 32,
        },
    }
    train(config)
    return config


def test_independent_base_and_adapter_probe(trained):
    result = verify(trained)
    assert result["loaded"]
    assert result["logit_max_abs_delta"] > 0
    assert result["tensor_count"] > 0


def test_fully_qualified_targets_are_resolved_against_the_base(trained):
    from safetensors.torch import load_file

    directory = Path(trained["output"])
    metadata_path = directory / "adapter_config.json"
    metadata = json.loads(metadata_path.read_text())
    tensors = load_file(directory / "adapter_model.safetensors")
    metadata["target_modules"] = sorted(
        name.removeprefix("base_model.model.").removesuffix(".lora_A.weight")
        for name in tensors
        if name.endswith(".lora_A.weight")
    )
    metadata_path.write_text(json.dumps(metadata))
    assert verify(trained)["loaded"]

    metadata["target_modules"].pop()
    metadata_path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="target modules differ"):
        verify(trained)


def test_mismatched_configuration_is_rejected(trained):
    config = dict(trained, preset={**trained["preset"], "alpha": 9})
    with pytest.raises(ValueError, match="rank or alpha"):
        verify(config)


def test_nonfinite_adapter_is_rejected(trained):
    from safetensors.torch import load_file, save_file

    path = Path(trained["output"]) / "adapter_model.safetensors"
    tensors = load_file(path)
    tensors[next(iter(tensors))][0, 0] = float("nan")
    save_file(tensors, path)
    with pytest.raises(ValueError, match="non-finite"):
        verify(trained)


def test_zero_adapter_is_rejected(trained):
    from safetensors.torch import load_file, save_file

    path = Path(trained["output"]) / "adapter_model.safetensors"
    tensors = load_file(path)
    for tensor in tensors.values():
        tensor.zero_()
    save_file(tensors, path)
    with pytest.raises(ValueError, match="no measurable logit change"):
        verify(trained)


def test_native_checkpoint_correspondence_and_wrong_selection(tmp_path):
    import torch
    from safetensors.torch import save_file

    from lorafactory.verify_peft import _compare_snapshot

    config = {
        "output": str(tmp_path / "adapter"),
        "preset": {
            "trainer": "unsloth",
            "device": "mlx",
            "alpha": 8,
            "rank": 4,
        },
    }
    tensor = torch.arange(32).reshape(8, 4).float()
    tensors = {"base_model.model.model.layers.0.q_proj.lora_A.weight": tensor.T}
    checkpoint = tmp_path / "native" / "checkpoint-1"
    checkpoint.mkdir(parents=True)
    (tmp_path / "result.json").write_text('{"selected_step":1}')
    metadata = checkpoint / "adapter_config.json"
    metadata.write_text('{"scale":2}')
    save_file(
        {"model.layers.0.q_proj.lora_a": tensor}, checkpoint / "adapters.safetensors"
    )
    assert _compare_snapshot(config, tensors)
    metadata.write_text('{"scale":1}')
    with pytest.raises(ValueError, match="scaling"):
        _compare_snapshot(config, tensors)
    metadata.write_text('{"scale":2}')
    tensor[0, 0] += 1
    with pytest.raises(ValueError, match="differs from selected checkpoint"):
        _compare_snapshot(config, tensors)
