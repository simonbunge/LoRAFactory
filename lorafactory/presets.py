"""Compile supported CPU trainer settings without importing an ML runtime."""

import json
import math
from importlib.metadata import PackageNotFoundError, version

DEFAULTS = dict(
    selection="final",
    rank=4,
    alpha=8,
    dropout=0.0,
    steps=10,
    learning_rate=0.01,
    seed=42,
    max_length=64,
    target_modules=["c_attn"],
    weight_decay=0.01,
    gradient_clip=1.0,
    micro_batch=1,
    accumulation=1,
    device="cpu",
    optimizer="AdamW",
    schedule="constant",
    quantization="none",
    dtype="float32",
)


def compile_preset(supplied):
    unknown = set(supplied) - set(DEFAULTS) - {"save_steps"}
    if unknown:
        raise ValueError(f"Unsupported trainer settings {sorted(unknown)}")
    config = {**DEFAULTS, **supplied}
    config.setdefault("save_steps", config["steps"])
    for k in [
        "rank",
        "alpha",
        "steps",
        "max_length",
        "save_steps",
        "micro_batch",
        "accumulation",
    ]:
        if type(config[k]) is not int or config[k] < 1:
            raise ValueError(f"{k} requires a positive integer")
    for k in ["learning_rate", "weight_decay", "gradient_clip", "dropout"]:
        if not math.isfinite(config[k]) or config[k] < 0:
            raise ValueError(f"Invalid {k}")
    if (
        config["dropout"] >= 1
        or config["learning_rate"] == 0
        or config["max_length"] < 2
    ):
        raise ValueError("Check dropout, learning rate and sequence length")
    if type(config["seed"]) is not int or not 0 <= config["seed"] < 2**32:
        raise ValueError("Seed must be an unsigned 32-bit integer")
    if (
        not isinstance(config["target_modules"], list)
        or not config["target_modules"]
        or not all(isinstance(m, str) and m for m in config["target_modules"])
    ):
        raise ValueError("Select one or more named target modules")
    for k in ["device", "optimizer", "schedule", "dtype"]:
        if config[k] != DEFAULTS[k]:
            raise ValueError(f"CPU connector supports {k}={DEFAULTS[k]} only")
    if config["quantization"] not in ("none", "cpu_int8_weight_only"):
        raise ValueError(
            "CPU connector supports quantization=none or cpu_int8_weight_only"
        )
    if config["quantization"] == "cpu_int8_weight_only" and (
        config["target_modules"] != ["c_attn"] or config["dropout"] != 0
    ):
        raise ValueError("CPU int8 supports only target_modules=[c_attn] and dropout=0")
    if config["selection"] not in ("final", "best_validation"):
        raise ValueError("Choose final or best_validation")
    if config["selection"] == "best_validation" and config["quantization"] != "none":
        raise ValueError(
            "Best validation selection requires the floating-point CPU trainer"
        )
    return config


def inspect_target(path, config, reasons):
    details = {
        "effective_batch": config["micro_batch"] * config["accumulation"],
        "steps": config["steps"],
        "trainable_parameters": None,
        "runtime": {},
    }
    for pkg in ["torch", "peft", "transformers"]:
        try:
            details["runtime"][pkg] = version(pkg)
        except PackageNotFoundError:
            reasons.append(f"Missing {pkg}. Install the ml extra.")
    cfg = json.loads((path / "config.json").read_text())
    if config["quantization"] == "cpu_int8_weight_only":
        details["quantization"] = {
            "storage": "int8 Conv1D weights, symmetric per output channel",
            "compute": "CPU float32",
            "embeddings_and_norms": "float32",
        }
        if cfg.get("model_type") != "gpt2":
            reasons.append("CPU int8 training supports GPT-2 only")
        if not (path / "model.safetensors").is_file():
            reasons.append("CPU int8 training requires an unsharded safetensors model")
        if (
            cfg.get("activation_function", "gelu_new") != "gelu_new"
            or cfg.get("scale_attn_weights", True) is not True
            or cfg.get("scale_attn_by_inverse_layer_idx")
            or cfg.get("reorder_and_upcast_attn")
            or cfg.get("add_cross_attention")
        ):
            reasons.append("CPU int8 trainer does not support this GPT-2 configuration")
    maximum = cfg.get("n_positions") or cfg.get("max_position_embeddings")
    if maximum and config["max_length"] > maximum:
        reasons.append(f"Maximum sequence length is {maximum}")
    if cfg.get("quantization_config"):
        reasons.append("Quantized weights require a compatible trainer")
    if (path / "model.safetensors").exists() or (
        path / "model.safetensors.index.json"
    ).exists():
        from .cross_connector import _shapes

        shapes = _shapes(path)
        if config["quantization"] == "cpu_int8_weight_only" and any(
            dtype not in ("F16", "BF16", "F32", "F64") for _, dtype in shapes.values()
        ):
            reasons.append("CPU int8 trainer requires floating-point source weights")
        params = 0
        for module in config["target_modules"]:
            hits = [
                (k, shape)
                for k, (shape, _) in shapes.items()
                if k.endswith("." + module + ".weight") and len(shape) == 2
            ]
            if not hits:
                reasons.append(f"Module {module} has no matrix")
            for key, shape in hits:
                if config["rank"] > min(shape):
                    reasons.append(f"Rank exceeds dimensions of {key}")
                params += sum(shape) * config["rank"]
        details["trainable_parameters"] = params
    else:
        reasons.append("Expected local safetensors model weights")
    return details
