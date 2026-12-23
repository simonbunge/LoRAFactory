"""Create a deterministic, tiny local Llama and tokenizer for offline tests.

The fixture contains random weights and has no useful language ability.  It is
small enough to exercise real training without using personal model caches or
downloading pretrained weights.
"""

import math
from pathlib import Path


def check_training(training, device, installation_id):
    """Validate the trainer and the independent PEFT evidence in any smoke test."""
    if training.get("backend") != f"unsloth-{device}":
        raise ValueError("Wrong training backend")
    if training.get("trainer_installation_id") != installation_id:
        raise ValueError("Wrong trainer installation")
    check = training.get("load_check") or {}
    delta = check.get("logit_max_abs_delta")
    if not (
        check.get("loaded") is True
        and check.get("native_checkpoint_match") is True
        and type(delta) in (int, float)
        and math.isfinite(delta)
        and delta > 0
    ):
        raise ValueError("Native checkpoint or PEFT verification failed")


def create_llama_fixture(output, seed=31):
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    words = [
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
        "green",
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
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
    ]
    words.extend(f"token{index}" for index in range(128 - len(words)))
    tokenizer = Tokenizer(
        models.WordLevel({token: i for i, token in enumerate(words)}, unk_token="<unk>")
    )
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    wrapped = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        bos_token="<bos>",
        eos_token="<eos>",
        unk_token="<unk>",
        pad_token="<pad>",
        model_max_length=256,
    )
    wrapped.save_pretrained(output)
    torch.manual_seed(seed)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=len(words),
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=32,
            max_position_embeddings=256,
            bos_token_id=2,
            eos_token_id=3,
            pad_token_id=0,
            tie_word_embeddings=False,
        )
    ).to(dtype=torch.float16, device="cpu")
    model.save_pretrained(output, safe_serialization=True)
    return {
        "path": str(output),
        "architecture": "LlamaForCausalLM",
        "seed": seed,
        "fixture": True,
    }


def prepare_probe(directory, device):
    """Prepare one supervised update with a private random model."""
    import json

    from .presets import compile_preset
    from .unsloth_jobs import _prepare

    base = directory / "base"
    create_llama_fixture(base)
    preset = compile_preset(
        dict(device=device, steps=1, max_length=64, learning_rate=0.001)
    )
    config = dict(
        base=str(base),
        output=str(directory / "adapter"),
        rows=[dict(prompt="question : hello", completion="answer : yes")],
        preset=preset,
    )
    (directory / "train.json").write_text(json.dumps(config))
    _prepare(config, directory)


if __name__ == "__main__":
    import sys

    prepare_probe(Path(sys.argv[1]), sys.argv[2])
