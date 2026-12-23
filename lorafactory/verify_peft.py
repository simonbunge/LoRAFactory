"""Independently inspect and load a locally produced PEFT LoRA adapter.

This command runs in the application's ML environment, separately from the
training environment. It never executes code from a model repository and does
not contact the Hub. Its probe uses one base-model instance on CPU.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def _compare_snapshot(config, tensors):
    """Verify plain LoRA conversion against the selected native checkpoint."""
    import math

    import torch
    from safetensors import safe_open

    preset = config["preset"]
    if preset.get("trainer") != "unsloth":
        return False
    root = Path(config["output"]).parent
    step = json.loads((root / "result.json").read_text())["selected_step"]
    selected = root / "native" / f"checkpoint-{int(step)}"
    mlx = preset["device"] == "mlx"
    if mlx:
        native = json.loads((selected / "adapter_config.json").read_text())
        if not math.isclose(
            float(native["scale"]), preset["alpha"] / preset["rank"], rel_tol=1e-6
        ):
            raise ValueError("MLX adapter scaling differs from the frozen plan")
    name = "adapters.safetensors" if mlx else "adapter_model.safetensors"
    with safe_open(selected / name, framework="pt", device="cpu") as snapshot:
        if len(snapshot.keys()) != len(tensors):
            raise ValueError("Checkpoint and PEFT tensor counts differ")
        for key, actual in tensors.items():
            source = key
            if mlx:
                module, factor = key.removeprefix("base_model.model.").rsplit(
                    ".lora_", 1
                )
                source = f"{module}.lora_{factor[0].lower()}"
            expected = snapshot.get_tensor(source)
            if not torch.equal(expected.T if mlx else expected, actual):
                raise ValueError(
                    f"PEFT export differs from selected checkpoint for {key}"
                )
    return True


def verify(config):
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors import safe_open
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = Path(config["base"]).resolve(strict=True)
    output = Path(config["output"]).resolve(strict=True)
    if not base.is_dir() or not output.is_dir():
        raise ValueError("Base and adapter must be local directories")
    metadata = json.loads((output / "adapter_config.json").read_text())
    preset = config["preset"]
    targets = set(preset["target_modules"])
    if not targets or any(
        not isinstance(target, str) or not target for target in targets
    ):
        raise ValueError("Expected explicit target module names")
    if metadata.get("peft_type") != "LORA":
        raise ValueError("Expected a PEFT LoRA adapter")
    if (
        metadata.get("r") != preset["rank"]
        or metadata.get("lora_alpha") != preset["alpha"]
    ):
        raise ValueError("Adapter rank or alpha differs from the training plan")
    metadata_targets = metadata.get("target_modules")
    if (
        not isinstance(metadata_targets, list)
        or not metadata_targets
        or any(not isinstance(target, str) or not target for target in metadata_targets)
    ):
        raise ValueError("Adapter target modules are invalid")
    if (
        metadata.get("bias", "none") != "none"
        or metadata.get("rank_pattern")
        or metadata.get("alpha_pattern")
        or metadata.get("modules_to_save")
        or metadata.get("use_rslora")
        or metadata.get("use_dora")
        or metadata.get("use_qalora")
        or metadata.get("lora_bias")
        or metadata.get("exclude_modules")
        or metadata.get("layers_to_transform")
        or metadata.get("layers_pattern")
        or metadata.get("target_parameters")
    ):
        raise ValueError("Adapter contains unsupported LoRA settings")
    if float(metadata.get("lora_dropout", 0)) != float(preset.get("dropout", 0)):
        raise ValueError("Adapter dropout differs from the training plan")

    path = output / "adapter_model.safetensors"
    tensors = {}
    with safe_open(path, framework="pt", device="cpu") as source:
        for name in source.keys():  # noqa: SIM118 - safe_open is not iterable
            if not name.endswith((".lora_A.weight", ".lora_B.weight")):
                raise ValueError(f"Unsupported adapter tensor {name}")
            value = source.get_tensor(name)
            if (
                value.ndim != 2
                or not value.is_floating_point()
                or not torch.isfinite(value).all()
            ):
                raise ValueError(f"Invalid or non-finite adapter tensor {name}")
            tensors[name] = value
    if not tensors:
        raise ValueError("Adapter contains no tensors")
    snapshot_match = _compare_snapshot(config, tensors)
    modules = {}
    for name, value in tensors.items():
        module, kind = name.rsplit(".lora_", 1)
        if not any(module.endswith("." + target) for target in targets):
            raise ValueError(f"Unexpected adapter target {module}")
        modules.setdefault(module, {})[kind[0]] = value
    seen = {
        target
        for target in targets
        if any(module.endswith("." + target) for module in modules)
    }
    if seen != targets:
        raise ValueError("Adapter does not contain every requested target")
    for module, pair in modules.items():
        if (
            set(pair) != {"A", "B"}
            or pair["A"].shape[0] != preset["rank"]
            or pair["B"].shape[1] != preset["rank"]
        ):
            raise ValueError(f"Adapter tensors have incompatible rank for {module}")

    rows = config.get("rows") or []
    if not rows:
        raise ValueError("A probe example is required for adapter verification")
    tokenizer = AutoTokenizer.from_pretrained(
        str(base), local_files_only=True, trust_remote_code=False
    )
    # Preserve the locally stored base dtype to limit CPU memory use.
    model = AutoModelForCausalLM.from_pretrained(
        str(base),
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype="auto",
        device_map="cpu",
    )
    base_dtype = str(next(model.parameters()).dtype).removeprefix("torch.")
    base_modules = {
        name
        for name, module in model.named_modules()
        if hasattr(module, "weight") and getattr(module.weight, "ndim", None) == 2
    }
    expected_modules = {
        "base_model.model." + name
        for name in base_modules
        if any(name.endswith("." + target) for target in targets)
    }
    metadata_modules = {
        "base_model.model." + name
        for name in base_modules
        if any(
            name == target or name.endswith("." + target) for target in metadata_targets
        )
    }
    if metadata_modules != expected_modules or any(
        not any(name == target or name.endswith("." + target) for name in base_modules)
        for target in metadata_targets
    ):
        raise ValueError("Adapter target modules differ from the training plan")
    if set(modules) != expected_modules:
        raise ValueError("Adapter target layers do not match the selected base")
    model = PeftModel.from_pretrained(
        model,
        str(output),
        local_files_only=True,
        is_trainable=False,
    ).eval()
    loaded = get_peft_model_state_dict(model, adapter_name="default")
    if set(loaded) != set(tensors):
        raise ValueError("PEFT did not load the complete adapter tensor set")
    for name, expected in tensors.items():
        actual = loaded[name].detach().cpu()
        if actual.shape != expected.shape or not torch.equal(
            actual, expected.to(actual.dtype)
        ):
            raise ValueError(f"PEFT loaded different weights for {name}")

    largest = 0.0
    probes = 0
    with torch.inference_mode():
        for row in rows[:3]:
            text = row.get("prompt", "") + row.get("completion", "")
            tokens = tokenizer(
                text,
                add_special_tokens=False,
                return_tensors="pt",
                truncation=True,
                max_length=min(64, int(preset.get("max_length", 512))),
            )
            if not tokens["input_ids"].numel():
                continue
            with model.disable_adapter():
                baseline = model(**tokens).logits.float()
            adapted = model(**tokens).logits.float()
            if not torch.isfinite(baseline).all() or not torch.isfinite(adapted).all():
                raise ValueError("Non-finite logits during adapter load check")
            largest = max(largest, float((adapted - baseline).abs().max()))
            probes += 1
    if not probes or largest == 0:
        raise ValueError(
            "Loaded adapter produced no measurable logit change on the probe examples"
        )
    return {
        "active_adapter": str(output),
        "format": "peft",
        "loaded": True,
        "device": "cpu",
        "base_dtype": base_dtype,
        "probe_examples": probes,
        "logit_max_abs_delta": largest,
        "tensor_count": len(tensors),
        "native_checkpoint_match": snapshot_match,
    }


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m lorafactory.verify_peft TRAIN_CONFIG.json")
    result = verify(json.loads(Path(sys.argv[1]).read_text()))
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
