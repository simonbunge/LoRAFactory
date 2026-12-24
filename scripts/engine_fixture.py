"""Create tiny deterministic GGUF model and LoRA fixtures without network access.

Install gguf and numpy in an isolated environment before running this script.
The model has random weights and is useful only for testing server integration.
"""

import argparse
import json
from pathlib import Path

import gguf
import numpy as np


def byte_tokens():
    """GPT-2's reversible representation of all possible input bytes."""
    visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    extras = [n for n in range(256) if n not in visible]
    symbols = dict(zip(visible + extras, visible + list(range(256, 256 + len(extras)))))
    return [chr(symbols[n]) for n in range(256)]


def write(path, tensors, *, adapter=False):
    rng = np.random.default_rng(20261224)
    writer = gguf.GGUFWriter(path, "llama")
    writer.add_name("LoRAFactory synthetic random Llama")
    if adapter:
        writer.add_type(gguf.GGUFType.ADAPTER)
        writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
        writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, 4.0)
    else:
        writer.add_context_length(128)
        writer.add_embedding_length(128)
        writer.add_block_count(2)
        writer.add_feed_forward_length(256)
        writer.add_head_count(4)
        writer.add_head_count_kv(4)
        writer.add_rope_dimension_count(32)
        writer.add_rope_freq_base(10000.0)
        writer.add_layer_norm_rms_eps(1e-5)
        writer.add_file_type(gguf.LlamaFileType.ALL_F32)
        writer.add_tokenizer_model("gpt2")
        writer.add_tokenizer_pre("default")
        writer.add_token_list(byte_tokens() + ["he", "<|bos|>", "<|eos|>"])
        writer.add_token_types(
            [gguf.TokenType.NORMAL] * 257 + [gguf.TokenType.CONTROL] * 2
        )
        writer.add_token_merges(["h e"])
        writer.add_bos_token_id(257)
        writer.add_eos_token_id(258)
        writer.add_add_bos_token(True)
        writer.add_add_eos_token(False)
        writer.add_vocab_size(259)
    for name, shape in tensors.items():
        if name.endswith("_norm.weight"):
            array = np.ones(shape, dtype=np.float32)
        else:
            array = rng.normal(0, 0.02, size=shape).astype(np.float32)
        writer.add_tensor(name, array)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def create(output):
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    tensors = {
        "token_embd.weight": (259, 128),
        "output_norm.weight": (128,),
        "output.weight": (259, 128),
    }
    for layer in range(2):
        prefix = f"blk.{layer}"
        tensors.update(
            {
                f"{prefix}.attn_norm.weight": (128,),
                f"{prefix}.attn_q.weight": (128, 128),
                f"{prefix}.attn_k.weight": (128, 128),
                f"{prefix}.attn_v.weight": (128, 128),
                f"{prefix}.attn_output.weight": (128, 128),
                f"{prefix}.ffn_norm.weight": (128,),
                f"{prefix}.ffn_gate.weight": (256, 128),
                f"{prefix}.ffn_down.weight": (128, 256),
                f"{prefix}.ffn_up.weight": (256, 128),
            }
        )
    model = output / "tiny-random-llama.gguf"
    adapter = output / "tiny-random-adapter.gguf"
    write(model, tensors)
    write(
        adapter,
        {
            "blk.0.attn_q.weight.lora_a": (4, 128),
            "blk.0.attn_q.weight.lora_b": (128, 4),
        },
        adapter=True,
    )
    return {"model": str(model), "adapter": str(adapter), "synthetic": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", help="Disposable directory for generated fixtures")
    print(json.dumps(create(parser.parse_args().output)))
