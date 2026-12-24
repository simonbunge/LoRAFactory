"""Supervised trainer recovery. Only checkpoints produced by supervised jobs are loadable."""

import hashlib
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from .catalog import manifest
from .runtimes import recovery_modes
from .store import encode

ACTIONS = {"checkpoints": "read", "recover_training": "run"}


def fingerprint(config):
    value = dict(
        validation=config.get("validation", []),
        rows=config["rows"],
        preset=config["preset"],
        plan=config.get("plan_digest"),
        base=config.get("base_digest"),
        python=sys.version,
        packages={p: version(p) for p in ["peft", "torch", "transformers"]},
        trainer=hashlib.sha256(
            Path(__file__).with_name("ml_cli.py").read_bytes()
        ).hexdigest(),
    )
    if config.get("preset", {}).get("quantization") == "cpu_int8_weight_only":
        value["int8_trainer"] = hashlib.sha256(
            Path(__file__).with_name("quant_sft.py").read_bytes()
        ).hexdigest()
        value["engine"] = hashlib.sha256(
            Path(__file__).with_name("torch_gpt2.py").read_bytes()
        ).hexdigest()
    return hashlib.sha256(encode(value).encode()).hexdigest()


def checkpoint_root(config):
    return Path(config["output"]).parent / "checkpoints"


def save(config, model, optimizer, scheduler, step, losses):
    import random
    import tempfile

    import torch

    root = checkpoint_root(config)
    root.mkdir(exist_ok=True, parents=True)
    stage = Path(tempfile.mkdtemp(dir=root, prefix=".partial-"))
    model.save_pretrained(stage, safe_serialization=True)
    torch.save(
        dict(
            step=step,
            optimizer=optimizer.state_dict(),
            scheduler=scheduler.state_dict(),
            torch_rng=torch.get_rng_state(),
            python_rng=random.getstate(),
            losses=losses,
        ),
        stage / "training_state.pt",
    )
    (stage / "resume.json").write_text(
        encode(
            dict(
                step=step,
                fingerprint=fingerprint(config),
                sampler="cyclic",
                next_row=step
                * config["preset"].get("micro_batch", 1)
                * config["preset"].get("accumulation", 1)
                % len(config["rows"]),
            )
        )
    )
    digest = manifest(stage)["digest"]
    destination = root / f"{step}-{digest}"
    if not destination.exists():
        stage.rename(destination)
    return destination


def load(config, model, optimizer, scheduler):
    import random

    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    recovery = config.get("recovery")
    if not recovery or recovery["mode"] == "restart":
        return []
    root = Path(recovery["path"])
    if manifest(root)["digest"] != recovery["digest"]:
        raise ValueError("Checkpoint changed after review")
    set_peft_model_state_dict(model, load_file(root / "adapter_model.safetensors"))
    if recovery["mode"] == "warm_start":
        return []
    meta = json.loads((root / "resume.json").read_text())
    if meta["fingerprint"] != fingerprint(config):
        raise ValueError(
            "Incompatible trainer or frozen inputs. Choose warm start or restart."
        )
    saved = torch.load(
        root / "training_state.pt", map_location="cpu", weights_only=True
    )
    optimizer.load_state_dict(saved["optimizer"])
    scheduler.load_state_dict(saved["scheduler"])
    torch.set_rng_state(saved["torch_rng"])
    random.setstate(saved["python_rng"])
    return saved["losses"]


def handle(store, action, p):
    job = store.job(p["id"])
    direct = (
        job["action"] == "factory_train"
        and job["payload"]["plan"]["method"] == "direct_sft"
    )
    transfer = job["action"] == "trans_run"
    if action == "recover_training":
        from .retirement import reject

        reject(job["action"], job["payload"])
    if not direct and not transfer:
        raise ValueError("Expected a direct SFT or Trans-LoRA training job")
    items = []
    location = "training" if direct else "transfers"
    for root in (store.root / location / job["id"]).glob(
        "attempt-*/checkpoints/[0-9]*-*"
    ):
        step, digest = root.name.split("-", 1)
        try:
            if not step.isdigit() or manifest(root)["digest"] != digest:
                continue
            config = json.loads((root.parent.parent / "train.json").read_text())
            meta = json.loads((root / "resume.json").read_text())
        except (ValueError, OSError):
            continue
        if config["preset"].get("trainer") == "unsloth":
            if meta.get("plan") != job["payload"]["plan"]["digest"] or meta.get(
                "step"
            ) != int(step):
                continue
            if meta.get("device") != config["preset"].get("device"):
                continue
            modes = recovery_modes(meta["device"])
        else:
            modes = ["warm_start", "restart"]
            if (
                config["preset"].get("selection") != "best_validation"
                and meta["fingerprint"] == fingerprint(config)
                and int(step) < int(config["preset"].get("steps", 10))
            ):
                modes.insert(0, "exact")
        item = dict(
            step=int(step),
            digest=digest,
            modes=[] if job.get("retired_reason") else modes,
        )
        items.append(item)
        if (
            action == "recover_training"
            and digest == p["digest"]
            and int(step) == int(p["step"])
        ):
            if p["mode"] not in modes:
                raise ValueError("Unavailable recovery mode")
            return store.enqueue(
                job["action"],
                {
                    **job["payload"],
                    "recovery": dict(
                        path=str(root),
                        digest=digest,
                        mode=p["mode"],
                        parent=job["id"],
                        step=int(step),
                    ),
                },
            )
    if action == "recover_training":
        raise ValueError("Checkpoint unavailable or changed")
    return {"items": sorted(items, key=lambda x: -x["step"])}


def supervise(store, job_id, config, start=0.05):
    root = Path(config["output"]).parent
    path = root / "train.json"
    path.write_text(encode(config))
    trainer = config["preset"].get("trainer")
    if trainer == "unsloth":
        from .unsloth_jobs import supervise as unsloth

        return unsloth(store, job_id, config, start)
    if trainer != "cpu_reference":
        raise ValueError(
            "Missing or unknown trainer. Review a fresh plan before training."
        )
    store.progress(job_id, start, "Starting CPU reference trainer")
    last = ""
    with (
        (root / "trainer.log").open("w") as log,
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "lorafactory.ml_cli",
                "train",
                "--config",
                str(path),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        ) as proc,
    ):
        for line in proc.stdout:
            log.write(line)
            log.flush()
            last = line
            if line.startswith('{"event":'):
                event = json.loads(line)
                store.progress(
                    job_id,
                    start
                    + (0.85 - start)
                    * event["step"]
                    / int(config["preset"].get("steps", 10)),
                    line.strip(),
                )
        if proc.wait():
            raise ValueError(f"Training failed. {last.strip()} See {log.name}")
    return json.loads(last)
