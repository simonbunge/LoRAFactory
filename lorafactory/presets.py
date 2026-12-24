"""Compile frozen trainer settings without importing an ML runtime."""

import json
import math
from importlib.metadata import PackageNotFoundError, version

from . import runtimes


def _shapes(directory):
    from pathlib import Path

    from safetensors import safe_open

    directory = Path(directory)
    index = directory / "model.safetensors.index.json"
    if index.exists():
        try:
            files = sorted(
                set(
                    json.loads(index.read_text(encoding="utf-8"))["weight_map"].values()
                )
            )
        except (FileNotFoundError, json.JSONDecodeError) as exc:
            raise ValueError(f"Cannot read {index.name}: {exc}") from exc
    else:
        files = ["model.safetensors"]
    shapes = {}
    for filename in files:
        path = directory / filename
        if path.parent.resolve() != directory.resolve() or not path.is_file():
            raise ValueError(f"Missing or unsafe safetensors shard {filename}")
        with safe_open(str(path), framework="np") as file:
            for key in file.keys():
                if key in shapes:
                    raise ValueError(f"Duplicate base weight {key}")
                tensor = file.get_slice(key)
                shapes[key] = (tuple(tensor.get_shape()), tensor.get_dtype())
    return shapes


CPU = dict(
    trainer="cpu_reference",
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


UNSLOTH = dict(
    CPU,
    trainer="unsloth",
    installation_id=None,
    target_modules=["q_proj", "v_proj"],
    device=None,
    dtype="float16",
    learning_rate=0.0002,
    max_length=512,
)


def compile_preset(supplied):
    if not isinstance(supplied, dict):
        raise ValueError("Expected a training preset object")
    trainer = supplied.get("trainer", "unsloth")
    if trainer not in ("unsloth", "cpu_reference"):
        raise ValueError("Choose unsloth or cpu_reference")
    defaults = UNSLOTH if trainer == "unsloth" else CPU
    unknown = set(supplied) - set(defaults) - {"save_steps"}
    if unknown:
        raise ValueError(f"Unsupported trainer settings {sorted(unknown)}")
    config = {**defaults, **supplied}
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
        if (
            type(config[k]) not in (int, float)
            or not math.isfinite(config[k])
            or config[k] < 0
        ):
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
    if len(set(config["target_modules"])) != len(config["target_modules"]):
        raise ValueError("Duplicate LoRA target modules")
    if config["selection"] not in ("final", "best_validation"):
        raise ValueError("Choose final or best_validation")
    if trainer == "unsloth":
        if "device" not in supplied:
            config["device"] = runtimes.select_trainer_recipe()["device"]
        if (
            not isinstance(config["device"], str)
            or config["device"] not in runtimes.TRAINER_PINS
        ):
            raise ValueError(
                "Select a training device from " + ", ".join(runtimes.TRAINER_PINS)
            )
        if config["installation_id"] is not None and not isinstance(
            config["installation_id"], str
        ):
            raise ValueError("Select a trainer installation by ID")
        if config["dtype"] not in ("float16", "bfloat16"):
            raise ValueError("Unsloth requires float16 or bfloat16")
        if config["optimizer"] != "AdamW" or config["schedule"] != "constant":
            raise ValueError("Unsloth connector requires AdamW and a constant schedule")
        if config["quantization"] not in ("none", "4bit"):
            raise ValueError("Unsloth supports quantization=none or 4bit")
        if (
            config["device"] == "cuda"
            and config["selection"] == "best_validation"
            and config["steps"] % config["save_steps"]
        ):
            raise ValueError("For CUDA best validation, save_steps must divide steps")
        return config
    for k in ["device", "optimizer", "schedule", "dtype"]:
        if config[k] != CPU[k]:
            raise ValueError(f"CPU connector supports {k}={CPU[k]} only")
    if config["quantization"] not in ("none", "cpu_int8_weight_only"):
        raise ValueError(
            "CPU connector supports quantization=none or cpu_int8_weight_only"
        )
    if config["quantization"] == "cpu_int8_weight_only" and (
        config["target_modules"] != ["c_attn"] or config["dropout"] != 0
    ):
        raise ValueError("CPU int8 supports only target_modules=[c_attn] and dropout=0")
    if config["selection"] == "best_validation" and config["quantization"] != "none":
        raise ValueError(
            "Best validation selection requires the floating-point CPU trainer"
        )
    return config


def resolve_trainer(store, preset, reasons):
    if preset["trainer"] == "cpu_reference":
        return None
    from .runtimes import trainer_installation

    try:
        runtime = trainer_installation(
            store, preset["installation_id"], preset["device"]
        )
        if (
            preset["device"] == "cuda"
            and preset["dtype"] == "bfloat16"
            and not runtime["probe"].get("bfloat16")
        ):
            reasons.append("This CUDA device does not support bfloat16")
        return runtime
    except (ValueError, OSError) as exc:
        reasons.append(str(exc))
        return None


def native_options(preset, validation):
    if preset.get("trainer") != "unsloth":
        return None
    if preset["device"] == "mlx":
        from .unsloth_mlx import options
    else:
        from .unsloth_cuda import options
    return options(preset, validation)


def inspect_target(path, config, reasons):
    details = {
        "effective_batch": config["micro_batch"] * config["accumulation"],
        "steps": config["steps"],
        "trainable_parameters": None,
        "runtime": {},
    }
    for pkg in ["torch", "peft", "transformers", "tokenizers", "safetensors"]:
        try:
            details["runtime"][pkg] = version(pkg)
        except PackageNotFoundError:
            reasons.append(f"Missing {pkg}. Install the ml extra.")
    cfg = json.loads((path / "config.json").read_text())
    if config.get("trainer") == "unsloth":
        if cfg.get("model_type") not in (
            "llama",
            "mistral",
            "qwen2",
            "qwen3",
            "gemma",
            "gemma2",
            "gemma3_text",
        ):
            reasons.append(
                f"Unsupported Unsloth text architecture: {cfg.get('model_type')}"
            )
        if (
            not (path / "tokenizer.json").is_file()
            and not (path / "tokenizer.model").is_file()
        ):
            reasons.append("Unsloth requires a local tokenizer")
        if cfg.get("auto_map") or cfg.get("quantization"):
            reasons.append(
                "Select standard local floating-point weights without custom code or prequantization"
            )
        details.update(
            backend=f"unsloth-{config['device']}",
            export="peft",
            recovery=runtimes.recovery_modes(config["device"]),
            quantization="none"
            if config["quantization"] == "none"
            else (
                "MLX runtime 4-bit affine"
                if config["device"] == "mlx"
                else "bitsandbytes runtime 4-bit"
            ),
        )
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
        shapes = _shapes(path)
        if config["quantization"] == "cpu_int8_weight_only" and any(
            dtype not in ("F16", "BF16", "F32", "F64") for _, dtype in shapes.values()
        ):
            reasons.append("CPU int8 trainer requires floating-point source weights")
        if config.get("trainer") == "unsloth":
            if any(
                dtype not in ("F16", "BF16", "F32")
                for key, (_, dtype) in shapes.items()
                if key.endswith(".weight")
            ):
                reasons.append(
                    "Unsloth requires floating-point safetensors. Choose 4bit to quantize at load."
                )
            if any(
                name
                not in {
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                }
                for name in config["target_modules"]
            ):
                reasons.append(
                    "Select attention or MLP projection module names for Unsloth"
                )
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
