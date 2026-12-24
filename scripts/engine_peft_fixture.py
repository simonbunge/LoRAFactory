"""Generate a small random Llama and PEFT adapter for local engine checks.

Run with the LoRAFactory ml extra. The generated weights have no practical
language ability and do not access the network.
"""

import argparse
import json
from pathlib import Path


def create(output):
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM

    from lorafactory.unsloth_fixture import create_llama_fixture

    output = Path(output).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Choose a new or empty fixture directory")
    output.mkdir(parents=True, exist_ok=True)
    model_path = output / "model"
    adapter_path = output / "adapter"
    create_llama_fixture(model_path)
    torch.manual_seed(31)
    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=128,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=64,
            max_position_embeddings=256,
            bos_token_id=2,
            eos_token_id=3,
            pad_token_id=0,
            tie_word_embeddings=False,
        )
    ).to(dtype=torch.float16, device="cpu")
    model.save_pretrained(model_path, safe_serialization=True)
    model.name_or_path = str(model_path)
    wrapped = get_peft_model(
        model,
        LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]),
    )
    for name, parameter in wrapped.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(parameter, mean=0, std=0.005)
    wrapped.save_pretrained(adapter_path, safe_serialization=True)
    return {
        "model": str(model_path),
        "adapter": str(adapter_path),
        "synthetic": True,
        "seed": 31,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output", help="New or empty directory for the generated fixture"
    )
    print(json.dumps(create(parser.parse_args().output)))
