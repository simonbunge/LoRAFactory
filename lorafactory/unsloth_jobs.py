"""Supervise a pinned Unsloth worker from a leased local job process."""

import json
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

from .catalog import manifest
from .data import tokenize
from .presets import native_options
from .runner import stop_child
from .runtimes import _environment, recovery_modes, trainer_installation
from .store import encode


def check_runtime(store, config):
    p = config["preset"]
    runtime = trainer_installation(store, p["installation_id"], p["device"])
    if runtime != config.get("trainer_runtime"):
        raise ValueError(
            "Unsloth installation changed after preview. Review a new plan."
        )
    packages = config["verifier_versions"]
    if not packages or any(version(k) != v for k, v in packages.items()):
        raise ValueError(
            "Tokenization or verification environment changed after preview"
        )
    if native_options(p, bool(config.get("validation"))) != config.get(
        "native_options"
    ):
        raise ValueError("Training options changed since preview")
    return runtime


def examples(tokenizer, rows, length):
    result = []
    for index, row in enumerate(rows):
        ids, labels = tokenize(tokenizer, row, length)
        ids, labels = ids[:length], labels[:length]
        if not any(y != -100 for y in labels[1:]):
            raise ValueError(f"Row {index} has no supervised tokens after truncation")
        result.append(dict(input_ids=ids, labels=labels))
    return result


def _checkpoint(root, config, step):
    """Only a completed trainer save event can publish a recovery snapshot."""
    p = config["preset"]
    source = root / "native" / f"checkpoint-{step}"
    name = (
        "adapters.safetensors" if p["device"] == "mlx" else "adapter_model.safetensors"
    )
    files = [source / name, source / "adapter_config.json"]
    if any(f.is_symlink() or not f.is_file() or f.stat().st_size == 0 for f in files):
        raise ValueError(f"Incomplete Unsloth checkpoint at step {step}")
    snapshots = root / "checkpoints"
    snapshots.mkdir(exist_ok=True)
    temp = Path(tempfile.mkdtemp(dir=snapshots, prefix=".partial-"))
    for file in files:
        shutil.copyfile(file, temp / file.name)
    meta = dict(
        step=step,
        plan=config["plan_digest"],
        base=config["base_digest"],
        trainer="unsloth",
        device=p["device"],
        installation_id=p["installation_id"],
    )
    (temp / "resume.json").write_text(encode(meta))
    digest = manifest(temp)["digest"]
    target = snapshots / f"{step}-{digest}"
    temp.rename(target)
    return target


def _prepare(config, root):
    from transformers import AutoTokenizer

    p = config["preset"]
    tokenizer = AutoTokenizer.from_pretrained(
        config["base"], local_files_only=True, trust_remote_code=False
    )
    native = dict(base=config["base"], output=config["output"], preset=p)
    for group in ("rows", "validation"):
        native[group] = examples(tokenizer, config.get(group, []), p["max_length"])
    if not native["rows"]:
        raise ValueError("Training slice is empty")
    if p["selection"] == "best_validation" and not native["validation"]:
        raise ValueError("Best validation requires a validation slice")
    recovery = config.get("recovery")
    if recovery:
        check = Path(recovery["path"])
        if manifest(check)["digest"] != recovery["digest"]:
            raise ValueError("Checkpoint changed after review")
        meta = json.loads((check / "resume.json").read_text())
        if (
            meta.get("plan") != config["plan_digest"]
            or meta.get("base") != config["base_digest"]
        ):
            raise ValueError("Checkpoint does not match the frozen plan")
        if recovery["mode"] not in recovery_modes(p["device"]):
            raise ValueError("Unsupported Unsloth recovery mode")
        if recovery["mode"] != "restart":
            native["recovery"] = recovery
    path = root / "unsloth.json"
    path.write_text(encode(native))
    return path


def supervise(store, job_id, config, start):
    p = config["preset"]
    runtime = check_runtime(store, config)
    root = Path(config["output"]).parent
    store.progress(
        job_id, start, "Tokenizing the reviewed training and validation slices"
    )
    path = _prepare(config, root)
    env = _environment(root)
    (root / "home").mkdir(exist_ok=True)

    runner = Path(__file__).with_name("unsloth_runner.py").resolve()
    cmd = [runtime["python"], "-I", "-u", str(runner), str(path)]
    store.progress(job_id, start, f"Training with Unsloth on {p['device'].upper()}")
    checkpoints = {}
    last = ""
    with (
        (root / "trainer.log").open("w", encoding="utf-8") as log,
        subprocess.Popen(
            cmd,
            cwd=root,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
        ) as proc,
    ):
        try:
            for line in proc.stdout:
                log.write(line)
                log.flush()
                last = line.strip() or last
                if not line.startswith('{"event":'):
                    continue
                event = json.loads(line)
                if event.get("event") not in ("step", "checkpoint", "validation"):
                    continue
                step = event["step"]
                if type(step) is not int or not 1 <= step <= p["steps"]:
                    raise ValueError("Unsloth reported an invalid step")
                if event["event"] == "checkpoint":
                    checkpoints[step] = _checkpoint(root, config, step)
                    event["path"] = str(checkpoints[step])
                store.progress(
                    job_id, start + (0.85 - start) * step / p["steps"], encode(event)
                )
        except Exception:
            stop_child(proc)
            raise
        if proc.wait():
            raise ValueError(f"Unsloth training failed. {last[-500:]} See {log.name}")
    result = json.loads((root / "result.json").read_text())
    selected = result["selected_step"]
    if (
        result["steps"] != p["steps"]
        or result["output"] != config["output"]
        or selected not in checkpoints
        or not result["losses"]
    ):
        raise ValueError(
            "Unsloth did not produce a complete training result and selected checkpoint"
        )
    result["checkpoint"] = str(checkpoints[selected])
    result["trainer_installation_id"] = runtime["id"]
    result["trainer_version"] = runtime["versions"]["unsloth"]
    store.progress(
        job_id, 0.88, "Verifying the exported adapter in a separate PEFT process"
    )
    if manifest(config["base"])["digest"] != config["base_digest"]:
        raise ValueError("Base model changed during training")
    check = subprocess.run(
        [sys.executable, "-m", "lorafactory.verify_peft", str(root / "train.json")],
        env=env,
        capture_output=True,
        text=True,
    )
    (root / "verification.log").write_text(check.stdout + check.stderr)
    if check.returncode:
        raise ValueError(
            f"PEFT reload failed. {check.stderr.strip()[-500:]} See {root / 'verification.log'}"
        )
    result["load_check"] = json.loads(check.stdout.strip().splitlines()[-1])
    if not result["load_check"].get("loaded"):
        raise ValueError("Unverified PEFT adapter")
    return result
