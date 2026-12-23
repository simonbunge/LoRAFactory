"""Unsloth's Apple Silicon trainer. Only the isolated worker imports ML packages."""

import json
import math
import sys
from pathlib import Path


def probe():
    import mlx.core as mx
    from unsloth_zoo.mlx.loader import FastMLXModel
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig

    if not mx.metal.is_available() or mx.default_device() != mx.gpu:
        raise ValueError("Unsloth MLX requires an available Apple Metal GPU")
    if not (FastMLXModel.get_peft_model and MLXTrainer.train and MLXTrainingConfig):
        raise ValueError("Missing Unsloth MLX training API")
    with mx.stream(mx.gpu):
        if (mx.ones((2, 2)) @ mx.ones((2, 2)))[0, 0].item() != 2:
            raise ValueError("Metal matrix probe failed")
    return {"device": "mlx", "name": mx.device_info()["device_name"]}


def options(p, validation):
    return dict(
        per_device_train_batch_size=p["micro_batch"],
        gradient_accumulation_steps=p["accumulation"],
        max_steps=p["steps"],
        learning_rate=p["learning_rate"],
        max_seq_length=p["max_length"],
        optim="adamw",
        lr_scheduler_type="constant",
        warmup_steps=0,
        weight_decay=p["weight_decay"],
        max_grad_norm=p["gradient_clip"],
        seed=p["seed"],
        save_steps=p["save_steps"],
        eval_steps=p["save_steps"] if validation else 0,
        logging_steps=1,
        report_to="none",
        dataset_order="sequential",
        length_sorted_microbatches=False,
        append_eos=False,
        packing=False,
        gradient_checkpointing=True,
        load_best_model_at_end=False,  # Reload the selected snapshot explicitly.
    )


def emit(event, step, **data):
    print(json.dumps(dict(event=event, step=step, **data), allow_nan=False), flush=True)


def load_snapshot(model, path):
    import mlx.core as mx
    from mlx.utils import tree_flatten

    # Partial loads are valid only if every trainable parameter is restored.
    trained = dict(tree_flatten(model.trainable_parameters()))
    saved = mx.load(str(Path(path) / "adapters.safetensors"))
    if trained.keys() != saved.keys() or any(
        v.shape != trained[k].shape or v.dtype != trained[k].dtype
        for k, v in saved.items()
    ):
        raise ValueError("Checkpoint LoRA tensors do not match the frozen model")
    model.load_weights(list(saved.items()), strict=False)


def train(config):
    probe()
    from unsloth_zoo.mlx.loader import FastMLXModel
    from unsloth_zoo.mlx.trainer import MLXTrainer, MLXTrainingConfig

    p = config["preset"]
    output = Path(config["output"])
    native = output.parent / "native"
    rows, valid = config["rows"], config.get("validation") or []
    quantized = p["quantization"] == "4bit"
    model, tokenizer = FastMLXModel.from_pretrained(
        model_name=config["base"],
        max_seq_length=p["max_length"],
        dtype=p["dtype"],
        load_in_4bit=quantized,
        text_only=True,
        trust_remote_code=False,
        random_state=p["seed"],
    )
    targets = {
        name: layer
        for name, layer in model.named_modules()
        if name.split(".")[-1] in p["target_modules"]
    }
    if {name.split(".")[-1] for name in targets} != set(p["target_modules"]):
        raise ValueError("Unsloth MLX did not resolve every requested LoRA module")
    for name, layer in targets.items():
        bits = getattr(layer, "bits", None)
        if bits != (4 if quantized else None):
            raise ValueError(
                f"{name} loaded with unexpected quantization ({bits} bits)"
            )
    model = FastMLXModel.get_peft_model(
        model,
        r=p["rank"],
        lora_alpha=p["alpha"],
        lora_dropout=p["dropout"],
        target_modules=p["target_modules"],
        max_seq_length=p["max_length"],
        use_gradient_checkpointing="mlx",
        random_state=p["seed"],
    )
    recovery = config.get("recovery")
    if recovery and recovery["mode"] != "restart":
        if recovery["mode"] != "warm_start":
            raise ValueError("Unsloth MLX supports adapter warm start only")
        load_snapshot(model, recovery["path"])

    losses, history, saved = [], [], []

    class Checkpoints:
        def on_step_end(self, args, state, control, **kwargs):
            if state.global_step == p["steps"]:
                control.should_save = True
                control.should_evaluate = bool(valid)
            return control

        def on_save(self, args, state, control, **kwargs):
            step = state.global_step
            root = native / f"checkpoint-{step}"
            if not (root / "adapters.safetensors").is_file():
                raise ValueError(f"Unsloth did not save adapter at step {step}")
            saved.append(step)
            emit("checkpoint", step, path=str(root))

    def logged(step, total, loss, lr, speed, peak, elapsed, tokens, grad=None):
        losses.append(loss)
        emit(
            "step",
            step,
            loss=loss,
            lr=lr,
            tokens_per_second=speed,
            peak_memory_gb=peak,
            elapsed=elapsed,
            tokens=tokens,
            grad_norm=grad,
        )

    def validated(step, loss, perplexity):
        history.append({"step": step, "validation_loss": loss})
        emit("validation", step, validation_loss=loss)

    args = MLXTrainingConfig(output_dir=str(native), **options(p, bool(valid)))
    trainer = MLXTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=rows,
        eval_dataset=valid or None,
        args=args,
        callbacks=[Checkpoints()],
    )
    trainer.add_step_callback(logged)
    trainer.add_eval_callback(validated)
    trainer.train()
    steps = p["steps"]
    if (
        len(losses) != steps
        or steps not in saved
        or not all(map(math.isfinite, losses))
    ):
        raise ValueError("Unsloth training incomplete or non-finite")
    if valid and (
        not history or not all(math.isfinite(x["validation_loss"]) for x in history)
    ):
        raise ValueError("Missing or non-finite validation loss")
    selected = steps
    if p["selection"] == "best_validation":
        selected = min(history, key=lambda item: item["validation_loss"])["step"]
    checkpoint = native / f"checkpoint-{selected}"
    load_snapshot(model, checkpoint)
    model.save_lora_adapters(str(output), adapter_format="peft")
    return dict(
        output=str(output),
        steps=steps,
        selected_step=selected,
        validation=history,
        losses=losses,
        checkpoint=str(checkpoint),
        exact_resume_supported=False,
        backend="unsloth-mlx",
    )


if __name__ == "__main__" and sys.argv[1:] == ["--probe"]:
    print(json.dumps(probe()))
