"""Subprocess model operations for Trans-LoRA, always using local weights."""

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def run(config):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(1)
    tokenizer = AutoTokenizer.from_pretrained(config["base"], local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(config["base"], local_files_only=True)
    if config.get("adapter"):
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, config["adapter"], is_trainable=False)
    model.eval()
    outputs = []
    with torch.no_grad():
        for index, prompt in enumerate(config["prompts"]):
            torch.manual_seed(int(config.get("seed", 42)) + index)
            inputs = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=int(config.get("max_input_tokens", 48)),
            )
            if model.config.model_type != "gpt2":
                inputs.pop("token_type_ids", None)
            if not inputs["input_ids"].shape[1]:
                raise ValueError("Model prompt has no tokens")
            kwargs = {
                "max_new_tokens": int(config.get("max_new_tokens", 8)),
                "do_sample": bool(config.get("sample", True)),
                "pad_token_id": tokenizer.pad_token_id,
                "eos_token_id": tokenizer.eos_token_id,
                "min_new_tokens": min(2, int(config.get("max_new_tokens", 8))),
                "suppress_tokens": [
                    x
                    for x in (
                        tokenizer.pad_token_id,
                        tokenizer.unk_token_id,
                        tokenizer.bos_token_id,
                    )
                    if x is not None and x != tokenizer.eos_token_id
                ],
            }
            if kwargs["do_sample"]:
                kwargs.update(
                    temperature=float(config.get("temperature", 1.0)),
                    top_k=int(config.get("top_k", 20)),
                )
            output = model.generate(**inputs, **kwargs)
            token_ids = output[0, inputs["input_ids"].shape[1] :].tolist()
            outputs.append(
                {
                    "text": tokenizer.decode(
                        token_ids, skip_special_tokens=True
                    ).strip(),
                    "tokens": len(token_ids),
                    "token_ids": token_ids,
                    "truncated": len(token_ids) >= kwargs["max_new_tokens"]
                    and (not token_ids or token_ids[-1] != tokenizer.eos_token_id),
                }
            )
    return {"outputs": outputs, "active_adapter": config.get("adapter")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    print(json.dumps(run(json.loads(Path(args.config).read_text()))), flush=True)


if __name__ == "__main__":
    main()
