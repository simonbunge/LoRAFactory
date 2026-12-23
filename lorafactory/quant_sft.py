"""CPU GPT-2 weight-only int8 SFT with FP32 LoRA and FP32 computation.

Frozen Conv1D matrices are stored as symmetric per-output-channel int8 with
FP32 scales. They are dequantized for each matmul. Embeddings, normalization
and biases remain FP32. This is not integer-matmul acceleration or QLoRA.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path


def quantize(weight):
    import torch

    if (
        weight.ndim != 2
        or not weight.is_floating_point()
        or not torch.isfinite(weight).all()
    ):
        raise ValueError("Quantized weights must be finite floating-point matrices")
    maximum = weight.abs().amax(dim=0)
    scale = torch.where(maximum == 0, torch.ones_like(maximum), maximum / 127.0)
    data = (weight / scale).round().clamp(-127, 127).to(torch.int8)
    return data, scale


def dequantize(data, scale):
    import torch

    if data.dtype != torch.int8:
        raise ValueError("Expected int8 quantized storage")
    return data.float() * scale


class Int8GPT2:
    def __init__(self, base, preset):
        import torch

        from .torch_gpt2 import GPT2TorchEngine

        engine = GPT2TorchEngine(base)
        self.torch, self.config, self.tokenizer = torch, engine.config, engine.tokenizer
        if (
            preset.get("target_modules") != ["c_attn"]
            or float(preset.get("dropout", 0)) != 0
        ):
            raise ValueError(
                "Int8 CPU trainer supports only c_attn LoRA with dropout=0"
            )
        self.full = {}
        self.quant = {}
        for name, value in engine.weights.items():
            if any(
                name.endswith("." + suffix + ".weight")
                for suffix in ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")
            ):
                self.quant[name] = quantize(value)
            else:
                self.full[name] = value
        del engine
        self.rank, self.alpha = preset["rank"], preset["alpha"]
        torch.manual_seed(preset["seed"])
        self.params = torch.nn.ParameterDict()
        width = self.config["n_embd"]
        for i in range(self.config["n_layer"]):
            a = torch.nn.Parameter(torch.empty(self.rank, width))
            torch.nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            self.params[f"a{i}"] = a
            self.params[f"b{i}"] = torch.nn.Parameter(torch.zeros(3 * width, self.rank))

    def weight(self, name):
        if name in self.quant:
            return dequantize(*self.quant[name])
        return self.full[name]

    def logits(self, ids):
        torch = self.torch
        F, c = torch.nn.functional, self.config
        ids = torch.as_tensor(ids, dtype=torch.long)
        if ids.ndim == 1:
            ids = ids[None, :]
        length, hidden, heads = ids.shape[1], c["n_embd"], c["n_head"]
        if ids.ndim != 2 or length < 1 or length > c["n_positions"]:
            raise ValueError("Sequence exceeds GPT-2 context")
        eps = c.get("layer_norm_epsilon", 1e-5)
        x = F.embedding(ids, self.weight("transformer.wte.weight")) + F.embedding(
            torch.arange(length).unsqueeze(0), self.weight("transformer.wpe.weight")
        )
        for i in range(c["n_layer"]):
            prefix = f"transformer.h.{i}."

            def norm(value, name):
                return F.layer_norm(
                    value,
                    (hidden,),
                    self.weight(prefix + name + ".weight"),
                    self.weight(prefix + name + ".bias"),
                    eps,
                )

            def conv(value, name):
                out = value @ self.weight(prefix + name + ".weight") + self.weight(
                    prefix + name + ".bias"
                )
                if name == "attn.c_attn":
                    out = out + (
                        value @ self.params[f"a{i}"].T @ self.params[f"b{i}"].T
                    ) * (self.alpha / self.rank)
                return out

            q, k, v = conv(norm(x, "ln_1"), "attn.c_attn").split(hidden, -1)
            batch = ids.shape[0]
            q, k, v = (
                z.reshape(batch, length, heads, hidden // heads).transpose(1, 2)
                for z in (q, k, v)
            )
            scores = (q @ k.transpose(-1, -2)) / math.sqrt(hidden // heads)
            scores = scores.masked_fill(
                ~torch.ones((length, length), dtype=torch.bool).tril(),
                torch.finfo(scores.dtype).min,
            )
            h = (
                (torch.softmax(scores, -1) @ v)
                .transpose(1, 2)
                .contiguous()
                .reshape(batch, length, hidden)
            )
            x = x + conv(h, "attn.c_proj")
            h = conv(norm(x, "ln_2"), "mlp.c_fc")
            h = (
                0.5
                * h
                * (1 + torch.tanh(math.sqrt(2 / math.pi) * (h + 0.044715 * h.pow(3))))
            )
            x = x + conv(h, "mlp.c_proj")
        x = F.layer_norm(
            x,
            (hidden,),
            self.weight("transformer.ln_f.weight"),
            self.weight("transformer.ln_f.bias"),
            eps,
        )
        head = self.full.get("lm_head.weight", self.full["transformer.wte.weight"])
        return x @ head.T

    def save_pretrained(self, output, safe_serialization=True):
        from peft import LoraConfig
        from safetensors.torch import save_file

        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        conf = LoraConfig(
            r=self.rank,
            lora_alpha=self.alpha,
            lora_dropout=0.0,
            target_modules=["c_attn"],
            bias="none",
            task_type="CAUSAL_LM",
            fan_in_fan_out=True,
        )
        conf.save_pretrained(str(output))
        tensors = {}
        for i in range(self.config["n_layer"]):
            prefix = f"base_model.model.transformer.h.{i}.attn.c_attn."
            tensors[prefix + "lora_A.weight"] = (
                self.params[f"a{i}"].detach().cpu().contiguous()
            )
            tensors[prefix + "lora_B.weight"] = (
                self.params[f"b{i}"].detach().cpu().contiguous()
            )
        save_file(
            tensors,
            str(output / "adapter_model.safetensors"),
            metadata={"format": "pt"},
        )

    def load_factors(self, root):
        from safetensors.torch import load_file

        tensor = load_file(str(Path(root) / "adapter_model.safetensors"))
        with self.torch.no_grad():
            for i in range(self.config["n_layer"]):
                prefix = f"base_model.model.transformer.h.{i}.attn.c_attn."
                self.params[f"a{i}"].copy_(tensor[prefix + "lora_A.weight"])
                self.params[f"b{i}"].copy_(tensor[prefix + "lora_B.weight"])


def train(config):
    import torch

    from . import recovery
    from .catalog import manifest
    from .ml_cli import infer

    preset = config["preset"]
    if config.get("recovery") and config["recovery"]["mode"] not in (
        "exact",
        "warm_start",
        "restart",
    ):
        raise ValueError("Unsupported recovery mode")
    model = Int8GPT2(config["base"], preset)
    tokenizer = model.tokenizer
    rows = config["rows"]
    if not rows:
        raise ValueError("Training slice is empty")
    random.seed(preset["seed"])
    sequences = []
    for row in rows:
        prefix = tokenizer.encode(row["prompt"], add_special_tokens=False)
        completion = tokenizer.encode(row["completion"], add_special_tokens=False) + [
            tokenizer.eos_token_id
        ]
        ids = (prefix + completion)[: preset["max_length"]]
        labels = ([-100] * len(prefix) + completion)[: preset["max_length"]]
        if len(ids) < 2 or all(x == -100 for x in labels[1:]):
            raise ValueError("Sample has no supervised tokens after truncation")
        sequences.append((torch.tensor(ids), torch.tensor(labels)))
    optimizer = torch.optim.AdamW(
        model.params.parameters(),
        lr=preset["learning_rate"],
        weight_decay=preset["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    losses = []
    restart = config.get("recovery")
    if restart and restart["mode"] != "restart":
        root = Path(restart["path"])
        if manifest(root)["digest"] != restart["digest"]:
            raise ValueError("Checkpoint changed after review")
        model.load_factors(root)
        if restart["mode"] == "exact":
            if json.loads((root / "resume.json").read_text())[
                "fingerprint"
            ] != recovery.fingerprint(config):
                raise ValueError(
                    "Incompatible trainer or frozen inputs. Choose warm start or restart."
                )
            state = torch.load(
                root / "training_state.pt", map_location="cpu", weights_only=True
            )
            optimizer.load_state_dict(state["optimizer"])
            scheduler.load_state_dict(state["scheduler"])
            torch.set_rng_state(state["torch_rng"])
            random.setstate(state["python_rng"])
            losses = state["losses"]
    checkpoint = None
    for step in range(len(losses), preset["steps"]):
        optimizer.zero_grad()
        total_loss = 0.0
        for n in range(preset["accumulation"]):
            batch = [
                sequences[
                    ((step * preset["accumulation"] + n) * preset["micro_batch"] + i)
                    % len(sequences)
                ]
                for i in range(preset["micro_batch"])
            ]
            ids = torch.nn.utils.rnn.pad_sequence(
                [v[0] for v in batch],
                batch_first=True,
                padding_value=tokenizer.pad_token_id or 0,
            )
            labels = torch.nn.utils.rnn.pad_sequence(
                [v[1] for v in batch], batch_first=True, padding_value=-100
            )
            # Right padding occurs after all supervised tokens, so a causal mask
            # prevents padded positions from influencing supervised outputs.
            logits = model.logits(ids)
            loss = (
                torch.nn.functional.cross_entropy(
                    logits[:, :-1, :].reshape(-1, logits.shape[-1]),
                    labels[:, 1:].reshape(-1),
                )
                / preset["accumulation"]
            )
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss")
            loss.backward()
            total_loss += float(loss.detach())
        if preset["gradient_clip"]:
            torch.nn.utils.clip_grad_norm_(
                model.params.parameters(), preset["gradient_clip"]
            )
        optimizer.step()
        scheduler.step()
        losses.append(total_loss)
        if (step + 1) % preset["save_steps"] == 0 or step + 1 == preset["steps"]:
            checkpoint = recovery.save(
                config, model, optimizer, scheduler, step + 1, losses
            )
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
                    "loss": total_loss,
                    "lr": scheduler.get_last_lr()[0],
                }
            ),
            flush=True,
        )
    output = Path(config["output"])
    model.save_pretrained(output)
    tokenizer.save_pretrained(output)
    check = infer(config["base"], rows[0]["prompt"], str(output), 1)
    return {
        "output": str(output),
        "steps": preset["steps"],
        "losses": losses,
        "checkpoint": str(checkpoint),
        "exact_resume_supported": True,
        "load_check": {"active_adapter": check["active_adapter"]},
        "quantization": {
            "mode": "cpu_int8_weight_only",
            "stored_dtype": "int8",
            "matrix_count": len(model.quant),
            "compute_dtype": "float32",
            "granularity": "symmetric per output channel",
            "embedding_and_norm_dtype": "float32",
        },
    }
