"""Small local Transformers/PEFT connector, executed in a separate process.

This module never downloads a model. All paths must refer to locally pinned assets.
"""

import argparse
import json
import os
import random
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def fixture(output):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    vocabulary = [
        "<pad>",
        "<unk>",
        "<bos>",
        "<eos>",
        "hello",
        "world",
        "question",
        "answer",
        "yes",
        "no",
        "good",
        "bad",
        "red",
        "blue",
        "one",
        "two",
        "three",
        ":",
        ".",
        "?",
        "user",
        "assistant",
        "classify",
        "positive",
        "negative",
        "test",
        "hello!",
    ]
    tokenizer = Tokenizer(
        models.WordLevel({t: i for i, t in enumerate(vocabulary)}, unk_token="<unk>")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    wrapped = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
        pad_token="<pad>",
    )
    wrapped.save_pretrained(output)
    torch.manual_seed(31)
    model = GPT2LMHeadModel(
        GPT2Config(
            vocab_size=len(vocabulary),
            n_positions=64,
            n_ctx=64,
            n_embd=32,
            n_layer=2,
            n_head=2,
            bos_token_id=2,
            eos_token_id=3,
            pad_token_id=0,
        )
    )
    model.save_pretrained(output, safe_serialization=True)
    return {
        "path": str(output),
        "architecture": "GPT2LMHeadModel",
        "vocab_size": len(vocabulary),
        "fixture": True,
    }


def infer(base, prompt, adapter=None, max_new_tokens=4):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, is_trainable=False)
    model.eval()
    encoded = tokenizer(prompt, return_tensors="pt")
    if model.config.model_type != "gpt2":
        encoded.pop("token_type_ids", None)
    if not encoded["input_ids"].shape[1]:
        encoded = {
            "input_ids": torch.tensor([[tokenizer.bos_token_id]]),
            "attention_mask": torch.ones((1, 1), dtype=torch.long),
        }
    with torch.no_grad():
        logits = model(**encoded).logits[0, -1].float().tolist()
        tokens = model.generate(
            **encoded,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    generated = tokens[0, encoded["input_ids"].shape[1] :].tolist()
    return {
        "text": tokenizer.decode(generated, skip_special_tokens=True),
        "output_ids": generated,
        "input_tokens": int(encoded["input_ids"].shape[1]),
        "logits": logits,
        "active_adapter": str(Path(adapter).resolve()) if adapter else None,
    }


def train(config):
    if config.get("preset", {}).get("quantization", "none") == "cpu_int8_weight_only":
        from .quant_sft import train as train_int8

        return train_int8(config)
    if config.get("preset", {}).get("quantization", "none") != "none":
        raise ValueError("Unsupported quantization")
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base, output = config["base"], Path(config["output"])
    rows = config["rows"]
    preset = config.get("preset", {})
    if not rows:
        raise ValueError("Training slice is empty")
    torch.manual_seed(int(preset.get("seed", 42)))
    random.seed(int(preset.get("seed", 42)))
    tokenizer = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(base, local_files_only=True)
    adapter = LoraConfig(
        r=int(preset.get("rank", 4)),
        lora_alpha=int(preset.get("alpha", 8)),
        lora_dropout=float(preset.get("dropout", 0)),
        target_modules=preset.get("target_modules", ["c_attn"]),
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, adapter)
    model.train()
    max_length = int(preset.get("max_length", 64))
    if max_length < 2:
        raise ValueError("max_length must be at least 2")
    encoded = []
    for row in rows + config.get("validation", []):
        from .data import tokenize

        ids, labels = tokenize(tokenizer, row, max_length)
        ids, labels = ids[:max_length], labels[:max_length]
        if len(ids) < 2 or all(x == -100 for x in labels[1:]):
            raise ValueError("Sample has no supervised tokens after truncation")
        encoded.append((torch.tensor([ids]), torch.tensor([labels])))
    validation, encoded = encoded[len(rows) :], encoded[: len(rows)]
    optimizer = torch.optim.AdamW(
        model.parameters(),
        weight_decay=float(preset.get("weight_decay", 0.01)),
        lr=float(preset.get("learning_rate", 0.01)),
    )
    steps = int(preset.get("steps", 10))
    if steps <= 0:
        raise ValueError("steps must be positive")
    output.mkdir(parents=True, exist_ok=True)
    from . import recovery

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    losses = recovery.load(config, model, optimizer, scheduler)
    interval = int(preset.get("save_steps", steps))
    if interval < 1:
        raise ValueError("save_steps must be positive")
    history = []
    best_loss = float("inf")
    best_path = None
    selected_step = steps
    for step in range(len(losses), steps):
        optimizer.zero_grad()
        micro = int(preset.get("micro_batch", 1))
        accum = int(preset.get("accumulation", 1))
        step_loss = 0.0
        for n in range(accum):
            batch = [
                encoded[((step * accum + n) * micro + i) % len(encoded)]
                for i in range(micro)
            ]
            pad = torch.nn.utils.rnn.pad_sequence
            ids = pad(
                [x[0].flatten() for x in batch],
                batch_first=True,
                padding_value=tokenizer.pad_token_id or 0,
            )
            labels = pad(
                [x[1].flatten() for x in batch], batch_first=True, padding_value=-100
            )
            loss = model(input_ids=ids, labels=labels).loss / accum
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            step_loss += float(loss.detach())
        if preset.get("gradient_clip", 1.0):
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(preset.get("gradient_clip", 1.0))
            )
        optimizer.step()
        scheduler.step()
        losses.append(step_loss)
        if (step + 1) % interval == 0 or step + 1 == steps:
            checkpoint = recovery.save(
                config, model, optimizer, scheduler, step + 1, losses
            )
            if validation:
                model.eval()
                with torch.inference_mode():
                    metric = sum(
                        float(model(input_ids=x, labels=y).loss) for x, y in validation
                    ) / len(validation)
                model.train()
                history.append({"step": step + 1, "validation_loss": metric})
                print(json.dumps({"event": "validation", **history[-1]}), flush=True)
                if metric < best_loss and preset.get("selection") == "best_validation":
                    best_loss, best_path, selected_step = metric, checkpoint, step + 1
            print(
                json.dumps(
                    {"event": "checkpoint", "step": step + 1, "path": str(checkpoint)}
                ),
                flush=True,
            )
        print(
            json.dumps(
                {
                    "event": "step",
                    "step": step + 1,
                    "loss": losses[-1],
                    "lr": scheduler.get_last_lr()[0],
                }
            ),
            flush=True,
        )
    if best_path is not None:
        from peft import set_peft_model_state_dict
        from safetensors.torch import load_file

        set_peft_model_state_dict(
            model, load_file(best_path / "adapter_model.safetensors")
        )
        checkpoint = best_path
    model.save_pretrained(output, safe_serialization=True)
    tokenizer.save_pretrained(output)
    del model, optimizer, scheduler
    check = infer(base, rows[0]["prompt"], str(output), 1)
    return {
        "output": str(output),
        "steps": steps,
        "selected_step": selected_step,
        "validation": history,
        "losses": losses,
        "load_check": {"active_adapter": check["active_adapter"]},
        "checkpoint": str(checkpoint),
        "exact_resume_supported": preset.get("selection") != "best_validation",
    }


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("fixture")
    p.add_argument("--output", required=True)
    p = commands.add_parser("infer")
    p.add_argument("--base", required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--adapter")
    p.add_argument("--max-new-tokens", type=int, default=4)
    p = commands.add_parser("train")
    p.add_argument("--config", required=True)
    args = parser.parse_args()
    if args.command == "fixture":
        result = fixture(args.output)
    elif args.command == "infer":
        result = infer(args.base, args.prompt, args.adapter, args.max_new_tokens)
    else:
        result = train(json.loads(Path(args.config).read_text()))
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
