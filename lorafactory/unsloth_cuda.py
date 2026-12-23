"""Run Unsloth's CUDA SFT trainer in an isolated process.

Inputs are already tokenized and carry the reviewed loss mask. This module has
no application imports so it can run in a separate uv-managed environment.
"""

import argparse
import json
import os
from pathlib import Path


def _offline():
    # Force these values even when the parent inherited conflicting settings.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["WANDB_DISABLED"] = "true"


def _examples(rows, max_length):
    if not isinstance(rows, list):
        raise ValueError("Training rows must be a list")  # noqa: TRY004
    encoded = []
    for i, row in enumerate(rows):
        ids, labels = row.get("input_ids"), row.get("labels")
        if not isinstance(ids, list) or not isinstance(labels, list):
            raise ValueError(f"Row {i} must include token IDs and labels")  # noqa: TRY004
        if not ids or len(ids) != len(labels) or len(ids) > max_length:
            raise ValueError(
                f"Row {i} has inconsistent or overlong token IDs and labels"
            )
        if any(type(x) is not int or x < 0 for x in ids) or any(
            type(y) is not int or (y != -100 and y != x) for x, y in zip(ids, labels)
        ):
            raise ValueError(f"Row {i} has invalid token IDs or labels")
        if len(ids) < 2 or all(y == -100 for y in labels[1:]):
            raise ValueError(f"Row {i} has no supervised tokens after truncation")
        encoded.append({"input_ids": list(ids), "labels": list(labels)})
    return encoded


def _collator(torch, pad_token_id):
    """Pad tokens while preserving every reviewed training label."""
    if pad_token_id is None:
        raise ValueError("The selected tokenizer has no padding token")

    def collate(batch):
        length = max(len(row["input_ids"]) for row in batch)
        return {
            "input_ids": torch.tensor(
                [
                    r["input_ids"] + [pad_token_id] * (length - len(r["input_ids"]))
                    for r in batch
                ],
                dtype=torch.long,
            ),
            "attention_mask": torch.tensor(
                [
                    [1] * len(r["input_ids"]) + [0] * (length - len(r["input_ids"]))
                    for r in batch
                ],
                dtype=torch.long,
            ),
            "labels": torch.tensor(
                [r["labels"] + [-100] * (length - len(r["labels"])) for r in batch],
                dtype=torch.long,
            ),
        }

    return collate


def _training_options(config):
    p = config["preset"]
    if p.get("device") != "cuda":
        raise ValueError("Unsloth CUDA requires device=cuda")
    if p.get("dtype") not in ("float16", "bfloat16"):
        raise ValueError("Unsloth CUDA requires float16 or bfloat16")
    if p.get("quantization") not in ("none", "4bit"):
        raise ValueError("Unsloth CUDA supports none or 4bit quantization")
    if (
        p.get("optimizer", "AdamW") != "AdamW"
        or p.get("schedule", "constant") != "constant"
    ):
        raise ValueError("Unsloth CUDA supports AdamW with the constant schedule")
    if p.get("selection", "final") not in ("final", "best_validation"):
        raise ValueError("Unsupported checkpoint selection")
    if config.get("recovery"):
        raise ValueError("Unsloth CUDA recovery is not yet supported")
    if not Path(config["base"]).is_absolute() or not Path(config["base"]).is_dir():
        raise ValueError("The pinned base must be an absolute local directory")
    if not Path(config["output"]).is_absolute():
        raise ValueError("The output must be an absolute path")
    train = _examples(config.get("rows"), int(p["max_length"]))
    validation = _examples(config.get("validation", []), int(p["max_length"]))
    if not train:
        raise ValueError("Training slice is empty")
    best = p.get("selection", "final") == "best_validation"
    if best and not validation:
        raise ValueError("Best validation selection requires validation examples")
    native = Path(config["output"]).parent / "native"
    kwargs = options(p, bool(validation))
    return train, validation, {"output_dir": str(native), **kwargs}


def options(p, validation):
    steps, save_steps = int(p["steps"]), int(p.get("save_steps", p["steps"]))
    best = p.get("selection", "final") == "best_validation"
    return {
        "max_steps": steps,
        "learning_rate": float(p["learning_rate"]),
        "weight_decay": float(p["weight_decay"]),
        "max_grad_norm": float(p["gradient_clip"]),
        "per_device_train_batch_size": int(p["micro_batch"]),
        "per_device_eval_batch_size": int(p["micro_batch"]),
        "gradient_accumulation_steps": int(p["accumulation"]),
        "gradient_checkpointing": False,
        "optim": "adamw_torch",
        "lr_scheduler_type": "constant",
        "warmup_steps": 0,
        "fp16": p["dtype"] == "float16",
        "bf16": p["dtype"] == "bfloat16",
        "seed": int(p["seed"]),
        "data_seed": int(p["seed"]),
        "logging_strategy": "steps",
        "logging_steps": 1,
        "save_strategy": "steps",
        "save_steps": save_steps,
        "eval_strategy": "steps" if validation else "no",
        "eval_steps": save_steps if validation else None,
        "load_best_model_at_end": best,
        "metric_for_best_model": "eval_loss" if best else None,
        "greater_is_better": False if best else None,
        "report_to": [],
        "disable_tqdm": True,
        "dataloader_num_workers": 0,
        "remove_unused_columns": False,
        "dataset_kwargs": {"skip_prepare_dataset": True},
        "packing": False,
        "max_length": int(p["max_length"]),
    }


def probe():
    """Check installed Unsloth and CUDA without allocating a model."""
    _offline()
    from importlib.metadata import PackageNotFoundError, version

    try:
        from unsloth import FastLanguageModel  # noqa: F401, I001

        import torch
        from trl import SFTTrainer  # noqa: F401
    except Exception as exc:
        raise ValueError(
            f"Unsloth CUDA dependencies could not be loaded: {exc}"
        ) from exc
    if not torch.cuda.is_available():
        raise ValueError("Unsloth CUDA requires an available NVIDIA CUDA device")
    if getattr(torch.version, "hip", None):
        raise ValueError("This Unsloth connector requires NVIDIA CUDA, not ROCm")
    packages = {}
    for package in (
        "unsloth",
        "unsloth-zoo",
        "torch",
        "transformers",
        "trl",
        "peft",
        "bitsandbytes",
    ):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    return {
        "device": "cuda",
        "name": torch.cuda.get_device_name(0),
        "cuda_version": torch.version.cuda,
        "bfloat16": bool(torch.cuda.is_bf16_supported()),
        "packages": packages,
    }


def train(config):
    _offline()
    train_rows, validation_rows, options = _training_options(config)
    # Unsloth patches Transformers and TRL during import.
    from unsloth import FastLanguageModel  # noqa: I001

    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    p = config["preset"]
    if not torch.cuda.is_available():
        raise ValueError("Unsloth CUDA requires an available NVIDIA CUDA device")
    if getattr(torch.version, "hip", None):
        raise ValueError("This Unsloth connector requires NVIDIA CUDA, not ROCm")
    if p["dtype"] == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This CUDA device does not support bfloat16")
    dtype = torch.bfloat16 if p["dtype"] == "bfloat16" else torch.float16
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config["base"],
        max_seq_length=int(p["max_length"]),
        dtype=dtype,
        load_in_4bit=p["quantization"] == "4bit",
        load_in_8bit=False,
        full_finetuning=False,
        device_map={"": "cuda:0"},
        fix_tokenizer=False,
        trust_remote_code=False,
        use_gradient_checkpointing=False,
        use_exact_model_name=True,
        offload_embedding=False,
        local_files_only=True,
    )
    loaded_4bit = bool(getattr(model, "is_loaded_in_4bit", False))
    if loaded_4bit != (p["quantization"] == "4bit"):
        raise ValueError(
            "Loaded model quantization differs from the frozen training plan"
        )
    requested = set(p["target_modules"])
    found = {
        name.rsplit(".", 1)[-1]
        for name, _ in model.named_modules()
        if name.rsplit(".", 1)[-1] in requested
    }
    if found != requested:
        raise ValueError(
            f"LoRA target modules were not found: {sorted(requested - found)}"
        )
    model = FastLanguageModel.get_peft_model(
        model,
        r=int(p["rank"]),
        lora_alpha=int(p["alpha"]),
        lora_dropout=float(p["dropout"]),
        target_modules=list(p["target_modules"]),
        bias="none",
        use_gradient_checkpointing=False,
        random_state=int(p["seed"]),
    )
    actual = model.peft_config["default"]
    if (
        actual.r != int(p["rank"])
        or actual.lora_alpha != int(p["alpha"])
        or actual.lora_dropout != float(p["dropout"])
        or set(actual.target_modules) != set(p["target_modules"])
    ):
        raise ValueError(
            "Effective LoRA configuration differs from the frozen training plan"
        )

    class Progress(TrainerCallback):
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == p["steps"]:
                control.should_save = True
                control.should_evaluate = bool(validation_rows)
            return control

        def on_log(self, args, state, control, logs=None, **kwargs):
            logs = logs or {}
            if "loss" in logs:
                print(
                    json.dumps(
                        {
                            "event": "step",
                            "step": state.global_step,
                            "loss": logs["loss"],
                            "lr": logs.get("learning_rate"),
                        }
                    ),
                    flush=True,
                )
            if "eval_loss" in logs:
                print(
                    json.dumps(
                        {
                            "event": "validation",
                            "step": state.global_step,
                            "validation_loss": logs["eval_loss"],
                        }
                    ),
                    flush=True,
                )

        def on_save(self, args, state, control, **kwargs):
            print(
                json.dumps(
                    {
                        "event": "checkpoint",
                        "step": state.global_step,
                        "path": str(
                            Path(args.output_dir) / f"checkpoint-{state.global_step}"
                        ),
                    }
                ),
                flush=True,
            )

    pad_token_id = tokenizer.pad_token_id
    if pad_token_id is None:
        # Padding is masked and never contributes to loss.
        pad_token_id = tokenizer.eos_token_id
    trainer = SFTTrainer(
        model=model,
        args=SFTConfig(**options),
        train_dataset=Dataset.from_list(train_rows),
        eval_dataset=Dataset.from_list(validation_rows) if validation_rows else None,
        processing_class=tokenizer,
        data_collator=_collator(torch, pad_token_id),
        callbacks=[Progress()],
    )
    trainer.train()
    output = Path(config["output"])
    output.mkdir(parents=True, exist_ok=True)
    trainer.model.save_pretrained(str(output), safe_serialization=True)
    if (
        not (output / "adapter_model.safetensors").is_file()
        or not (output / "adapter_config.json").is_file()
    ):
        raise ValueError("Unsloth did not export a complete PEFT adapter")
    history = trainer.state.log_history
    validation = [
        {"step": x["step"], "validation_loss": x["eval_loss"]}
        for x in history
        if "eval_loss" in x
    ]
    losses = [x["loss"] for x in history if "loss" in x]
    best_step = getattr(trainer.state, "best_global_step", None)
    if p.get("selection") == "best_validation" and best_step is None:
        checkpoint = getattr(trainer.state, "best_model_checkpoint", None)
        if not checkpoint:
            raise ValueError(
                "Trainer did not report the selected validation checkpoint"
            )
        best_step = int(Path(checkpoint).name.removeprefix("checkpoint-"))
    return {
        "output": str(output),
        "steps": trainer.state.global_step,
        "selected_step": best_step
        if p.get("selection") == "best_validation"
        else trainer.state.global_step,
        "validation": validation,
        "losses": losses,
        "checkpoint": None,
        "exact_resume_supported": False,
        "backend": "unsloth-cuda",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", nargs="?", choices=["train", "probe"])
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--config")
    args = parser.parse_args()
    if args.probe or args.action == "probe":
        result = probe()
    else:
        if args.action != "train" or not args.config:
            parser.error("train requires --config")
        result = train(json.loads(Path(args.config).read_text()))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
