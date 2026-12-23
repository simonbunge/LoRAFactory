"""Local Transformers/PEFT Cross-LoRA connector.

Only explicit one-to-one mappings are admitted. The caller pins and verifies
all input directories before calling this module. No remote code or downloads.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from .cross import project_matrix


def _json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read {path.name}: {exc}") from exc


def _shapes(directory):
    from safetensors import safe_open

    directory = Path(directory)
    index = directory / "model.safetensors.index.json"
    files = (
        sorted(set(_json(index)["weight_map"].values()))
        if index.exists()
        else ["model.safetensors"]
    )
    shapes = {}
    for filename in files:
        path = directory / filename
        if path.parent.resolve() != directory.resolve() or not path.is_file():
            raise ValueError(f"Missing or unsafe safetensors shard {filename}")
        with safe_open(str(path), framework="np") as f:
            for key in f.keys():
                if key in shapes:
                    raise ValueError(f"Duplicate base weight {key}")
                tensor = f.get_slice(key)
                shapes[key] = (tuple(tensor.get_shape()), tensor.get_dtype())
    return shapes


def _check_unequal_gpt2_mapping(name, mapping, source_shape, target_shape, scfg, tcfg):
    import numpy as np

    if not name.endswith(".attn.c_attn"):
        raise ValueError(
            f"Unequal-shape mapping for {name} is not validated; only GPT-2 fused QKV is supported"
        )
    source_width, target_width = scfg.get("n_embd"), tcfg.get("n_embd")
    heads = scfg.get("n_head")
    if not all(type(x) is int and x > 0 for x in (source_width, target_width, heads)):
        raise ValueError("GPT-2 dimensions and head count must be positive integers")
    if (
        source_width % heads
        or target_width % heads
        or source_shape != (3 * source_width, source_width)
        or target_shape != (3 * target_width, target_width)
    ):
        raise ValueError(f"Unsupported GPT-2 QKV layout for {name}")
    try:
        column = np.asarray(mapping["column_map"], dtype=np.float64)
        row = np.asarray(mapping["row_map"], dtype=np.float64)
        mapping_id = mapping["mapping_id"]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(
            f"Unequal-shape mapping for {name} requires named numeric row and column maps"
        ) from exc
    if not isinstance(mapping_id, str) or not mapping_id.strip():
        raise ValueError("Unequal-shape mapping requires a nonempty mapping_id")
    if (
        column.shape != (target_width, source_width)
        or row.shape != (3 * target_width, 3 * source_width)
        or not np.isfinite(column).all()
        or not np.isfinite(row).all()
    ):
        raise ValueError(f"Coordinate map dimensions or values invalid for {name}")
    gram = column.T @ column if target_width >= source_width else column @ column.T
    if not np.allclose(
        gram, np.eye(min(source_width, target_width)), atol=1e-10, rtol=1e-10
    ):
        raise ValueError(
            f"Coordinate map for {name} must have orthonormal rows or columns"
        )
    if not np.allclose(row, np.kron(np.eye(3), column), atol=1e-10, rtol=1e-10):
        raise ValueError(
            f"QKV row map for {name} must apply the same basis to each Q, K and V block"
        )
    for h in range(heads):
        target_slice = slice(
            h * (target_width // heads), (h + 1) * (target_width // heads)
        )
        source_start, source_end = (
            h * (source_width // heads),
            (h + 1) * (source_width // heads),
        )
        if np.any(np.abs(column[target_slice, :source_start]) > 1e-10) or np.any(
            np.abs(column[target_slice, source_end:]) > 1e-10
        ):
            raise ValueError(f"Coordinate map for {name} mixes attention heads")


def preview(
    source_base, target_base, adapter, mappings, decomposition_rank, export_rank
):
    """Inspect tensor headers without loading models or modifying any files.

    mappings is a list of exact module names in the base models. Only
    same-architecture, equal-shape modules are currently supported. Each
    source LoRA module must occur once and targets must be unique.
    """
    from safetensors import safe_open

    source_base, target_base, adapter = map(Path, (source_base, target_base, adapter))
    cfg = _json(adapter / "adapter_config.json")
    scfg, tcfg = _json(source_base / "config.json"), _json(target_base / "config.json")
    if scfg.get("model_type") != tcfg.get("model_type"):
        raise ValueError(
            "Different model architectures need a validated module mapping"
        )
    if scfg.get("model_type") != "gpt2":
        raise ValueError("Only the tested GPT-2 module mapping is currently supported")
    for key in ("n_layer", "n_head"):
        if scfg.get(key) != tcfg.get(key):
            raise ValueError(
                f"GPT-2 architecture differs at {key}; mapping requires validation"
            )
    if cfg.get("peft_type") != "LORA" or cfg.get("bias", "none") != "none":
        raise ValueError("Only standard LoRA adapters with no bias are supported")
    if any(
        cfg.get(k)
        for k in (
            "use_dora",
            "use_rslora",
            "use_qalora",
            "lora_bias",
            "modules_to_save",
            "rank_pattern",
            "alpha_pattern",
            "trainable_token_indices",
            "target_parameters",
        )
    ):
        raise ValueError(
            "Adapter uses an unsupported LoRA variant or additional trainable tensors"
        )
    if type(cfg.get("r")) is not int or cfg["r"] < 1:
        raise ValueError("Adapter rank must be a positive integer")
    if (
        not math.isfinite(float(cfg.get("lora_alpha", 0)))
        or float(cfg.get("lora_alpha", 0)) == 0
    ):
        raise ValueError("Adapter alpha must be finite and nonzero")
    ap = adapter / "adapter_model.safetensors"
    if not ap.is_file():
        raise ValueError("Adapter must contain adapter_model.safetensors")
    with safe_open(str(ap), framework="np") as f:
        keys = set(f.keys())
        prefix, ending = "base_model.model.", ".lora_A.weight"
        sources = {
            key[len(prefix) : -len(ending)]
            for key in keys
            if key.startswith(prefix) and key.endswith(ending)
        }
        expected = {
            prefix + name + suffix
            for name in sources
            for suffix in (".lora_A.weight", ".lora_B.weight")
        }
        if not sources or expected != keys:
            unsupported = sorted(keys ^ expected)
            raise ValueError(f"Unmapped or unsupported adapter tensors: {unsupported}")
        ashapes = {
            name: (
                tuple(f.get_slice(prefix + name + ".lora_A.weight").get_shape()),
                tuple(f.get_slice(prefix + name + ".lora_B.weight").get_shape()),
            )
            for name in sources
        }
    if not isinstance(mappings, list) or not mappings:
        raise ValueError("Provide explicit source and target module mappings")
    try:
        source_names = [m["source"] for m in mappings]
        target_names = [m["target"] for m in mappings]
    except (KeyError, TypeError) as exc:
        raise ValueError("Each mapping must name source and target modules") from exc
    if len(set(source_names)) != len(source_names) or set(source_names) != sources:
        raise ValueError(
            f"All adapter modules must be mapped exactly once. Missing: {sorted(sources - set(source_names))}; extra: {sorted(set(source_names) - sources)}"
        )
    if len(set(target_names)) != len(target_names):
        raise ValueError("Each target module may be mapped only once")
    # Matching full module names within the same architecture is the only
    # connector mapping validated today, including explicit fused tensors.
    if any(s != t for s, t in zip(source_names, target_names)):
        raise ValueError("Renamed or restructured modules require a validated mapping")
    source_shapes, target_shapes = _shapes(source_base), _shapes(target_base)
    rows = []
    for source, target, mapping in zip(source_names, target_names, mappings):
        sinfo, tinfo = (
            source_shapes.get(source + ".weight"),
            target_shapes.get(target + ".weight"),
        )
        a, b = ashapes[source]
        if not sinfo or not tinfo:
            raise ValueError(f"Missing base tensor for {source} -> {target}")
        sw, sdtype = sinfo
        tw, tdtype = tinfo
        if sdtype not in ("F16", "BF16", "F32", "F64") or tdtype not in (
            "F16",
            "BF16",
            "F32",
            "F64",
        ):
            raise ValueError(
                f"Unsupported or quantized tensor encoding for {source}: {sdtype}, {tdtype}"
            )
        if len(sw) != 2 or len(tw) != 2 or len(a) != 2 or len(b) != 2:
            raise ValueError(
                f"Unsupported shape mapping {source} {sw} -> {target} {tw}"
            )
        fan = bool(cfg.get("fan_in_fan_out"))
        logical = (sw[1], sw[0]) if fan else sw
        target_logical = (tw[1], tw[0]) if fan else tw
        if (b[0], a[1]) != logical or b[1] != a[0] or a[0] != cfg.get("r"):
            raise ValueError(f"Factor shapes for {source} do not match its base weight")
        if logical != target_logical:
            _check_unequal_gpt2_mapping(
                source, mapping, logical, target_logical, scfg, tcfg
            )
        rank_limit = min(*logical, *target_logical)
        if (
            type(decomposition_rank) is not int
            or type(export_rank) is not int
            or not (
                1 <= decomposition_rank <= rank_limit and 1 <= export_rank <= rank_limit
            )
        ):
            raise ValueError(
                f"Ranks for {source} must be integers between 1 and {rank_limit}"
            )
        rows.append(
            {
                "source": source,
                "target": target,
                "source_shape": list(logical),
                "target_shape": list(target_logical),
                "source_dtype": sdtype,
                "target_dtype": tdtype,
                "source_adapter_rank": a[0],
                "mapping_id": mapping.get("mapping_id"),
            }
        )
    return {
        "method": "cross_lora",
        "model_type": scfg.get("model_type"),
        "mapping": rows,
        "decomposition_rank": decomposition_rank,
        "export_rank": export_rank,
        "source_scale": float(cfg["lora_alpha"]) / cfg["r"],
        "export_scale": 1.0,
        "training_data_required": False,
        "optimizer_required": False,
        "precision": "float64",
        "mapping_coverage": len(rows),
        "limitations": [
            "GPT-2 same-name modules only; unequal widths require explicit head-preserving QKV coordinate maps",
            "Weights are loaded as float32 before float64 CPU SVD",
            "Unequal-width mapping is a tested extension, not specified by the paper; transfer quality is unverified",
        ],
    }


def execute(
    source_base,
    target_base,
    adapter,
    mappings,
    decomposition_rank,
    export_rank,
    output,
    cache=None,
):
    """Project and export an independently load-checked PEFT adapter."""
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForCausalLM
    from transformers.pytorch_utils import Conv1D

    plan = preview(
        source_base, target_base, adapter, mappings, decomposition_rank, export_rank
    )
    output = Path(output)
    if output.exists():
        raise ValueError("Output path already exists")
    start = time.monotonic()
    source = AutoModelForCausalLM.from_pretrained(
        str(source_base),
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.float32,
    )
    source = PeftModel.from_pretrained(
        source, str(adapter), is_trainable=False, local_files_only=True
    )
    target = AutoModelForCausalLM.from_pretrained(
        str(target_base),
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.float32,
    )
    config = LoraConfig(
        r=export_rank,
        lora_alpha=export_rank,
        lora_dropout=0.0,
        target_modules=[r["target"] for r in plan["mapping"]],
        bias="none",
        task_type="CAUSAL_LM",
        fan_in_fan_out=bool(
            _json(Path(adapter) / "adapter_config.json").get("fan_in_fan_out")
        ),
    )
    target = get_peft_model(target, config)
    source_modules, target_modules = (
        dict(source.named_modules()),
        dict(target.named_modules()),
    )
    expected = {"base_model.model." + row["target"] for row in plan["mapping"]}
    actual = {
        name for name, module in target_modules.items() if hasattr(module, "lora_A")
    }
    if actual != expected:
        raise ValueError(
            f"Target module coverage mismatch: {sorted(actual ^ expected)}"
        )
    diagnostics = []
    for row, supplied in zip(plan["mapping"], mappings):
        s = source_modules["base_model.model." + row["source"]]
        t = target_modules["base_model.model." + row["target"]]
        sbase, tbase = s.get_base_layer(), t.get_base_layer()
        if type(sbase) not in (torch.nn.Linear, Conv1D) or type(tbase) is not type(
            sbase
        ):
            raise ValueError(f"Unsupported actual module type for {row['source']}")
        sw, tw = (
            sbase.weight.detach().cpu().numpy(),
            tbase.weight.detach().cpu().numpy(),
        )
        if isinstance(sbase, Conv1D):
            sw, tw = sw.T, tw.T
        result = project_matrix(
            sw,
            tw,
            s.lora_A["default"].weight.detach().cpu().numpy(),
            s.lora_B["default"].weight.detach().cpu().numpy(),
            decomposition_rank=decomposition_rank,
            export_rank=export_rank,
            source_scale=float(s.scaling["default"]),
            exported_scale=float(t.scaling["default"]),
            row_map=supplied.get("row_map"),
            column_map=supplied.get("column_map"),
            mapping_id=supplied.get("mapping_id"),
            cache=cache,
            module=row["source"],
        )
        with torch.no_grad():
            t.lora_A["default"].weight.copy_(torch.from_numpy(result.a))
            t.lora_B["default"].weight.copy_(torch.from_numpy(result.b))
        diagnostics.append(
            {"source": row["source"], "target": row["target"], **result.diagnostics}
        )
    target.eval()
    token = torch.tensor([[int(getattr(target.config, "bos_token_id", None) or 0)]])
    with torch.no_grad():
        before = target(input_ids=token).logits.detach().float()
    output.parent.mkdir(parents=True, exist_ok=True)
    target.save_pretrained(str(output), safe_serialization=True)
    del source, target
    check_base = AutoModelForCausalLM.from_pretrained(
        str(target_base),
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.float32,
    )
    checked = PeftModel.from_pretrained(
        check_base, str(output), is_trainable=False, local_files_only=True
    )
    checked.eval()
    with torch.no_grad():
        after = checked(input_ids=token).logits.detach().float()
    if not torch.isfinite(after).all() or not torch.allclose(
        before, after, atol=1e-5, rtol=1e-5
    ):
        raise ValueError(
            "Exported target adapter failed independent reload or logits verification"
        )
    return {
        "plan": plan,
        "modules": diagnostics,
        "output": str(output),
        "load_check": {
            "loaded": True,
            "finite_logits": True,
            "max_logit_difference": float((before - after).abs().max()),
        },
        "elapsed_seconds": time.monotonic() - start,
    }


def main():
    import argparse
    import os

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    parser = argparse.ArgumentParser(
        description="Inspect or execute a local Cross-LoRA projection"
    )
    parser.add_argument("action", choices=("preview", "execute"))
    parser.add_argument(
        "--config", required=True, help="Path to a JSON object of connector arguments"
    )
    args = parser.parse_args()
    arguments = _json(Path(args.config))
    result = preview(**arguments) if args.action == "preview" else execute(**arguments)
    print(json.dumps(result, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
