"""Independent CPU GPT-2 forward engine for local safetensors fixtures.

Supports greedy decoding and standard PEFT LoRA on GPT-2 Conv1D projections.
No Transformers model or PEFT execution code is used. Each adapter is applied
on a fresh weight mapping; the shared base tensors are never mutated.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


class GPT2TorchEngine:
    def __init__(self, base):
        import torch
        from safetensors.torch import load_file
        from transformers import AutoTokenizer

        self.torch = torch
        self.base = Path(base)
        self.config = _read_json(self.base / "config.json")
        c = self.config
        if (
            c.get("model_type") != "gpt2"
            or c.get("activation_function", "gelu_new") != "gelu_new"
        ):
            raise ValueError("Torch GPT-2 engine requires GPT-2 with gelu_new")
        if (
            c.get("scale_attn_weights", True) is not True
            or c.get("scale_attn_by_inverse_layer_idx", False)
            or c.get("reorder_and_upcast_attn", False)
        ):
            raise ValueError("Unsupported GPT-2 attention scaling configuration")
        if c.get("add_cross_attention", False):
            raise ValueError("Cross-attention is unsupported")
        if not (self.base / "model.safetensors").is_file():
            raise ValueError("A single local model.safetensors file is required")
        self.weights = load_file(str(self.base / "model.safetensors"), device="cpu")
        if any(
            t.dtype not in (torch.float16, torch.bfloat16, torch.float32, torch.float64)
            for t in self.weights.values()
        ):
            raise ValueError("Only floating-point weights are supported")
        self.weights = {k: v.float() for k, v in self.weights.items()}
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(self.base), local_files_only=True, trust_remote_code=False
        )

    def _weights_for_adapter(self, adapter):
        import torch
        from safetensors.torch import load_file

        weights = dict(self.weights)
        if adapter is None:
            return weights
        adapter = Path(adapter)
        cfg = _read_json(adapter / "adapter_config.json")
        if cfg.get("peft_type") != "LORA" or cfg.get("bias", "none") != "none":
            raise ValueError("Only standard bias-free LoRA is supported")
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
            raise ValueError("Unsupported adapter variant")
        rank, alpha = cfg.get("r"), cfg.get("lora_alpha")
        if (
            type(rank) is not int
            or rank <= 0
            or not isinstance(alpha, (int, float))
            or not math.isfinite(alpha)
        ):
            raise ValueError("Invalid rank or alpha")
        if cfg.get("fan_in_fan_out") is not True:
            raise ValueError("GPT-2 Conv1D LoRA requires fan_in_fan_out")
        factors = load_file(str(adapter / "adapter_model.safetensors"), device="cpu")
        prefix, suffix = "base_model.model.", ".lora_A.weight"
        names = {
            k[len(prefix) : -len(suffix)]
            for k in factors
            if k.startswith(prefix) and k.endswith(suffix)
        }
        expected = {
            prefix + name + ending
            for name in names
            for ending in (".lora_A.weight", ".lora_B.weight")
        }
        if not names or set(factors) != expected:
            raise ValueError("Adapter contains unsupported or incomplete tensors")
        for name in names:
            if not any(
                name.endswith(end)
                for end in (".attn.c_attn", ".attn.c_proj", ".mlp.c_fc", ".mlp.c_proj")
            ):
                raise ValueError(f"Unsupported GPT-2 adapter module {name}")
            key = name + ".weight"
            if key not in weights:
                raise ValueError(f"Missing target tensor {key}")
            a, b = (
                factors[prefix + name + ".lora_A.weight"].float(),
                factors[prefix + name + ".lora_B.weight"].float(),
            )
            if (
                a.ndim != 2
                or b.ndim != 2
                or a.shape[0] != rank
                or b.shape[1] != rank
                or (a.shape[1], b.shape[0]) != tuple(weights[key].shape)
            ):
                raise ValueError(f"Invalid adapter shapes for {name}")
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise ValueError(f"Non-finite adapter weights for {name}")
            weights[key] = weights[key] + (b @ a).T * (alpha / rank)
        return weights

    def logits(self, input_ids, adapter=None, token_type_ids=None):
        torch = self.torch
        F = torch.nn.functional
        c, w = self.config, self._weights_for_adapter(adapter)
        ids = torch.as_tensor(input_ids, dtype=torch.long).reshape(1, -1)
        length = ids.shape[1]
        if length < 1 or length > c["n_positions"]:
            raise ValueError("Sequence length exceeds GPT-2 context")
        if (ids < 0).any() or (ids >= c["vocab_size"]).any():
            raise ValueError("Token id outside vocabulary")
        eps = c.get("layer_norm_epsilon", 1e-5)
        hidden, heads = c["n_embd"], c["n_head"]
        if hidden % heads:
            raise ValueError("Embedding width must be divisible by attention heads")
        with torch.no_grad():
            x = F.embedding(ids, w["transformer.wte.weight"]) + F.embedding(
                torch.arange(length).unsqueeze(0), w["transformer.wpe.weight"]
            )
            if token_type_ids is not None:
                types = torch.as_tensor(token_type_ids, dtype=torch.long).reshape(1, -1)
                if types.shape != ids.shape:
                    raise ValueError("token_type_ids must match input_ids")
                x = x + F.embedding(types, w["transformer.wte.weight"])
            for i in range(c["n_layer"]):
                prefix = f"transformer.h.{i}."

                def norm(value, key):
                    return F.layer_norm(
                        value,
                        (hidden,),
                        w[prefix + key + ".weight"],
                        w[prefix + key + ".bias"],
                        eps,
                    )

                def conv(value, key):
                    return (
                        value @ w[prefix + key + ".weight"] + w[prefix + key + ".bias"]
                    )

                h = norm(x, "ln_1")
                q, k, v = conv(h, "attn.c_attn").split(hidden, dim=-1)
                q, k, v = (
                    t.reshape(1, length, heads, hidden // heads).transpose(1, 2)
                    for t in (q, k, v)
                )
                scores = (q @ k.transpose(-1, -2)) / math.sqrt(hidden // heads)
                mask = torch.ones((length, length), dtype=torch.bool).tril()
                scores = scores.masked_fill(~mask, torch.finfo(scores.dtype).min)
                attention = torch.softmax(scores, dim=-1) @ v
                attention = (
                    attention.transpose(1, 2).contiguous().reshape(1, length, hidden)
                )
                x = x + conv(attention, "attn.c_proj")
                h = conv(norm(x, "ln_2"), "mlp.c_fc")
                h = (
                    0.5
                    * h
                    * (
                        1.0
                        + torch.tanh(
                            math.sqrt(2.0 / math.pi) * (h + 0.044715 * h.pow(3))
                        )
                    )
                )
                x = x + conv(h, "mlp.c_proj")
            x = F.layer_norm(
                x,
                (hidden,),
                w["transformer.ln_f.weight"],
                w["transformer.ln_f.bias"],
                eps,
            )
            lm_head = w.get("lm_head.weight", w["transformer.wte.weight"])
            logits = x @ lm_head.T
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite inference output")
        return logits[0, -1]

    def infer(self, prompt, adapter=None, max_new_tokens=4):
        if type(max_new_tokens) is not int or max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        encoded = self.tokenizer(prompt)
        tokens = encoded["input_ids"]
        types = encoded.get("token_type_ids")
        if not tokens:
            tokens = [self.config.get("bos_token_id") or 0]
            types = None
        original = list(tokens)
        first_logits = None
        for _ in range(max_new_tokens):
            logits = self.logits(tokens, adapter, types)
            if first_logits is None:
                first_logits = logits.tolist()
            token = int(logits.argmax().item())
            tokens.append(token)
            if types is not None:
                types.append(types[-1])
            if token == self.config.get("eos_token_id"):
                break
        generated = tokens[len(original) :]
        return {
            "text": self.tokenizer.decode(generated, skip_special_tokens=True),
            "output_ids": generated,
            "logits": first_logits,
            "active_adapter": str(Path(adapter).resolve()) if adapter else None,
            "engine": "torch-gpt2-local",
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--adapter")
    parser.add_argument("--max-new-tokens", type=int, default=4)
    args = parser.parse_args()
    print(
        json.dumps(
            GPT2TorchEngine(args.base).infer(
                args.prompt, args.adapter, args.max_new_tokens
            ),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
