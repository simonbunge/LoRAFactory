"""Pinned PEFT dtype conversion and merge jobs with independent load checks."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from .catalog import Catalog

ACTIONS = {
    "conversion_preview": "read",
    "conversion_launch": "run",
    "conversion_job": "run",
}


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _preview(store, p):
    method = p.get("method")
    if method not in ("adapter_dtype", "merge"):
        raise ValueError("Choose adapter_dtype or merge")
    catalog = Catalog(store)
    base = catalog.get_asset(p["base_id"])
    adapter = catalog.get_asset(p["adapter_id"])
    if base["kind"] != "model" or adapter["kind"] != "adapter":
        raise ValueError("A model and adapter are required")
    target = (
        adapter["metadata"].get("target_base_id")
        or adapter["metadata"].get("target_base")
        or adapter["metadata"].get("base_id")
    )
    if target != base["id"]:
        raise ValueError("Adapter target lineage must identify the selected base")
    from .factory import _resolve

    _resolve(store, base["id"], base["manifest_digest"])
    _resolve(store, adapter["id"], adapter["manifest_digest"])
    dtype = p.get("dtype") if method == "adapter_dtype" else None
    if method == "adapter_dtype" and dtype not in ("float32", "float16", "bfloat16"):
        raise ValueError("Choose float32, float16 or bfloat16")
    plan = {
        "method": method,
        "base_id": base["id"],
        "base_digest": base["manifest_digest"],
        "adapter_id": adapter["id"],
        "adapter_digest": adapter["manifest_digest"],
        "dtype": dtype,
        "output_kind": "adapter" if method == "adapter_dtype" else "model",
        "warnings": [
            "Conversion may change numerical results. An independent load and logits check is required."
        ],
    }
    plan["digest"] = hashlib.sha256(_canonical(plan).encode()).hexdigest()
    return plan


def handle(store, action, p):
    if action == "conversion_preview":
        return {"plan": _preview(store, p)}
    if action == "conversion_launch":
        plan = _preview(store, p)
        if p.get("expected_digest") != plan["digest"]:
            raise ValueError("Conversion inputs changed since preview")
        return {"job": store.enqueue("conversion_job", {"plan": plan})}
    raise ValueError(f"Unknown conversion action {action}")


def execute(store, action, p, job_id):
    if action != "conversion_job":
        raise ValueError("Unknown conversion job")
    plan = p["plan"]
    catalog = Catalog(store)
    base = catalog.resolve_verified(plan["base_id"], plan["base_digest"])
    adapter = catalog.resolve_verified(plan["adapter_id"], plan["adapter_digest"])
    output = (
        store.root
        / "conversions"
        / job_id
        / f"attempt-{store.job(job_id)['attempt']}"
        / "output"
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    config = {
        "method": plan["method"],
        "base": base["path"],
        "adapter": adapter["path"],
        "dtype": plan["dtype"],
        "output": str(output),
    }
    config_path = output.parent / "conversion.json"
    config_path.write_text(_canonical(config), encoding="utf-8")
    store.progress(job_id, 0.05, "Starting isolated conversion")
    process = subprocess.run(
        [sys.executable, "-m", "lorafactory.conversion", "--config", str(config_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    (output.parent / "conversion.log").write_text(
        process.stdout + "\n" + process.stderr, encoding="utf-8"
    )
    if process.returncode:
        raise ValueError(f"Conversion failed. See {output.parent / 'conversion.log'}")
    try:
        result = json.loads(process.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise ValueError("Conversion returned no valid result") from exc
    metadata = {
        "origin": "converted",
        "conversion_method": plan["method"],
        "conversion_job_id": job_id,
        "source_adapter_id": plan["adapter_id"],
        "source_adapter_digest": plan["adapter_digest"],
        "source_base_id": plan["base_id"],
        "source_base_digest": plan["base_digest"],
        "plan_digest": plan["digest"],
        "conversion_dtype": plan["dtype"],
    }
    if plan["method"] == "adapter_dtype":
        metadata.update(
            target_base_id=plan["base_id"],
            target_base_digest=plan["base_digest"],
            production_method=catalog.get_asset(plan["adapter_id"])["metadata"].get(
                "production_method", "unknown"
            ),
        )
    else:
        metadata.update(
            derived_from_base_id=plan["base_id"], merged_adapter_id=plan["adapter_id"]
        )
    store.progress(job_id, 0.9, "Registering load-checked output")
    asset = catalog.import_local(str(output), plan["output_kind"], metadata=metadata)
    store.progress(job_id, 1, "Conversion complete")
    return {"asset": asset, "verification": result}


def convert(config):
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM

    base, adapter, output = (Path(config[k]) for k in ("base", "adapter", "output"))
    if output.exists():
        raise ValueError("Output path already exists")
    # Do not execute remote modeling code or access the network.
    model = AutoModelForCausalLM.from_pretrained(
        str(base),
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.float32,
    )
    model = PeftModel.from_pretrained(
        model, str(adapter), local_files_only=True, is_trainable=False
    ).eval()
    token = torch.tensor([[int(getattr(model.config, "bos_token_id", None) or 0)]])
    with torch.no_grad():
        reference = model(input_ids=token).logits.detach().float()
    output.mkdir(parents=True)
    if config["method"] == "adapter_dtype":
        dtype = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }[config["dtype"]]
        source = load_file(str(adapter / "adapter_model.safetensors"), device="cpu")
        converted = {}
        for key, tensor in source.items():
            if not tensor.is_floating_point():
                raise ValueError(f"Non-floating tensor {key} cannot be converted")
            value = tensor.to(dtype=dtype).contiguous()
            if not torch.isfinite(value).all():
                raise ValueError(f"Conversion produces non-finite values in {key}")
            converted[key] = value
        save_file(
            converted,
            str(output / "adapter_model.safetensors"),
            metadata={"format": "pt"},
        )
        shutil.copy2(adapter / "adapter_config.json", output / "adapter_config.json")
        del model
        clean = AutoModelForCausalLM.from_pretrained(
            str(base),
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype=torch.float32,
        )
        loaded = PeftModel.from_pretrained(
            clean, str(output), local_files_only=True, is_trainable=False
        ).eval()
        tolerance = {"float32": 1e-5, "float16": 2e-3, "bfloat16": 2e-2}[
            config["dtype"]
        ]
    elif config["method"] == "merge":
        merged = model.merge_and_unload(safe_merge=True).eval()
        merged.save_pretrained(str(output), safe_serialization=True)
        for name in (
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "added_tokens.json",
            "vocab.json",
            "merges.txt",
            "tokenizer.model",
        ):
            path = base / name
            if path.is_file() and not path.is_symlink():
                shutil.copy2(path, output / name)
        del model, merged
        loaded = AutoModelForCausalLM.from_pretrained(
            str(output),
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype=torch.float32,
        ).eval()
        tolerance = 1e-4
    else:
        raise ValueError("Unknown conversion method")
    with torch.no_grad():
        actual = loaded(input_ids=token).logits.detach().float()
    difference = float((reference - actual).abs().max())
    if not torch.isfinite(actual).all() or not torch.allclose(
        reference, actual, atol=tolerance, rtol=tolerance
    ):
        raise ValueError(
            f"Output failed independent logits verification, max difference {difference}"
        )
    return {
        "loaded": True,
        "finite_logits": True,
        "max_logit_difference": difference,
        "tolerance": tolerance,
        "method": config["method"],
        "dtype": config["dtype"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(
        json.dumps(convert(json.loads(Path(args.config).read_text())), allow_nan=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
