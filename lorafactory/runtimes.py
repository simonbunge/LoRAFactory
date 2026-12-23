"""Reviewed installations for the scorer and isolated training runtimes."""

import hashlib
import inspect
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from importlib.metadata import distributions
from pathlib import Path

from .benchmark import score_case, score_results
from .store import encode

VENV_PYTHON = Path("Scripts/python.exe" if os.name == "nt" else "bin/python")
VENV_SITE = (
    Path("Lib/site-packages")
    if os.name == "nt"
    else Path(
        f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
    )
)


def _platform_environment():
    """Retain just the OS settings needed to start tools in a private environment."""
    return {
        k: os.environ[k]
        for k in ("SYSTEMROOT", "WINDIR", "TEMP", "TMP", "COMSPEC", "PATHEXT")
        if k in os.environ
    }


ACTIONS = {
    "runtime_recipes": "read",
    "runtime_preview": "read",
    "runtime_install": "admin",
    "runtime_probe": "admin",
    "runtime_retire": "admin",
    "runtime_score": "run",
}


def source():
    return (
        "import math,sys,json\nfrom typing import Any\n"
        + inspect.getsource(score_case)
        + "\n"
        + inspect.getsource(score_results)
        + '\nif __name__=="__main__": print(json.dumps(score_results(**json.load(sys.stdin))))\n'
    ).encode()


def recipe():
    return dict(
        id="scorer-v1",
        name="Deterministic scorer",
        version="1.0",
        role="scorer",
        python=sys.version,
        platform=platform.platform(),
        sha256=hashlib.sha256(source()).hexdigest(),
        isolation="Trusted uv environment, native host access, offline installation. No generated code.",
        steps=[
            "uv venv --offline --no-project --python " + sys.executable + " env",
            "Copy bundled scorer with pinned hash",
            "Run correct, incorrect and timeout cases in new environment",
        ],
        prerequisites=["uv", "Current Python interpreter"],
        source="lorafactory/benchmark.py",
        outputs=["env", "scorer.py"],
    )


TRAINER_PINS = {
    "mlx": [
        "unsloth==2026.12.14",
        "unsloth-zoo==2026.12.11",
        "mlx==0.33.0",
        "mlx-lm==0.32.2",
        "mlx-vlm==0.8.5",
        "transformers==5.18.0",
        "trl==1.20.0",
        "peft==0.22.0",
        "datasets==4.8.5",
        "torch==2.14.1",
    ],
    "cuda": [
        "unsloth==2026.12.14",
        "unsloth-zoo==2026.12.11",
        "transformers==5.18.0",
        "trl==1.20.0",
        "peft==0.22.0",
        "datasets==4.8.5",
        "torch==2.14.1",
        "bitsandbytes==0.51.0",
    ],
}


def recovery_modes(device):
    """Capabilities of each connector, independent of the host reading a saved job."""
    return {"mlx": ["warm_start", "restart"], "cuda": ["restart"]}[device]


def _file_hash(path):
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


def trainer_recipe(device):
    """Return the reviewed recipe, including the current launcher hashes."""
    if device not in TRAINER_PINS:
        raise ValueError("Unknown trainer device")
    system, machine = platform.system(), platform.machine().lower()
    packages = TRAINER_PINS[device].copy()
    wheel_sources = []
    if device == "mlx":
        label = "Apple Silicon · MLX"
        compatible = system == "Darwin" and machine in ("arm64", "aarch64")
        os_version = platform.mac_ver()[0]
        try:
            compatible = compatible and int(os_version.split(".")[0]) >= 15
        except ValueError:
            compatible = False
        reason = None if compatible else "Requires macOS 15 or later on Apple Silicon"
    else:
        label = "NVIDIA · CUDA"
        compatible = system in ("Linux", "Windows") and machine in ("x86_64", "amd64")
        reason = (
            None
            if compatible
            else "Requires x86-64 Linux or Windows with an NVIDIA CUDA GPU"
        )
        if system == "Windows":
            # The default Windows torch wheel has no CUDA support. Restrict
            # the additional wheel sources to these two pinned distributions.
            packages = [
                p + "+cu130" if p.startswith("torch==") else p for p in packages
            ]
            packages.extend(
                ["torchvision==0.29.1+cu130", "triton-windows==3.9.0.post30"]
            )
            for project in ("torch", "torchvision"):
                wheel_sources.extend(
                    [
                        "--find-links",
                        f"https://download.pytorch.org/whl/cu130/{project}/",
                    ]
                )
    python = Path("env") / VENV_PYTHON
    path = Path(__file__).parent
    wrappers = {
        name: _file_hash(path / name)
        for name in (
            "unsloth_runner.py",
            f"unsloth_{device}.py",
            "unsloth_jobs.py",
            "runtimes.py",
            "unsloth_fixture.py",
            "presets.py",
            "data.py",
            "verify_peft.py",
        )
    }
    return dict(
        id=f"unsloth-{device}",
        name="Unsloth " + label.replace(" · ", " "),
        version="2026.12.14",
        role="trainer",
        device=device,
        device_label=label,
        recovery_modes=recovery_modes(device),
        supported=compatible,
        reason=reason,
        python=sys.version,
        platform=platform.platform(),
        packages=packages,
        wheel_sources=wheel_sources,
        wrapper_hashes=wrappers,
        isolation=(
            "Separate uv environment on this host with filesystem access. "
            + (
                "Installation contacts PyPI and the listed PyTorch wheel directories. "
                if wheel_sources
                else "Installation contacts PyPI. "
            )
            + "Model operations use offline caches."
        ),
        source="https://pypi.org/project/unsloth/2026.12.14/",
        commands=[
            f"uv venv --offline --no-project --python {sys.executable} env",
            f"uv pip install --python {python} " + " ".join(wheel_sources + packages),
            f"{python} -I -u unsloth_{device}.py --probe",
            f"{python} -I -u unsloth_runner.py <fixture>/unsloth.json",
            f"{sys.executable} -m lorafactory.verify_peft <fixture>/train.json",
        ],
        steps=[
            "Create an isolated uv environment",
            "Install the listed package versions and resolve their dependencies",
            "Probe the trainer imports and physical device",
            "Train one step on a disposable random Llama and independently verify the PEFT delta",
        ],
        prerequisites=[
            "uv",
            "LoRAFactory ml extra for tokenization and independent PEFT verification",
            reason or "Compatible accelerator",
        ],
        outputs=["env", "resolved package versions", "device probe"],
    )


def trainer_recipes():
    return [trainer_recipe(device) for device in TRAINER_PINS]


def select_trainer_recipe(device="auto"):
    """Resolve a host-compatible recipe. Only its training probe can verify a GPU."""
    if device != "auto":
        if device not in TRAINER_PINS:
            raise ValueError(f"Unknown training device {device!r}")
        selected = trainer_recipe(device)
        if not selected["supported"]:
            raise ValueError(f"{selected['id']} unavailable. {selected['reason']}")
        return selected
    offered = trainer_recipes()
    matches = [r for r in offered if r["supported"]]
    if not matches:
        reasons = ". ".join(f"{r['id']} — {r['reason']}" for r in offered)
        raise ValueError(f"No compatible Unsloth trainer on this host. {reasons}")
    if len(matches) != 1:
        choices = ", ".join(r["device"] for r in matches)
        raise ValueError(f"Select a training device explicitly from {choices}")
    return matches[0]


def recipes():
    return [recipe(), *trainer_recipes()]


def _recipe(recipe_id):
    for item in recipes():
        if item["id"] == recipe_id:
            return item
    raise ValueError("Unknown recipe")


def recipe_digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def _inventory(python):
    """Read the isolated environment without executing its Python or any package code."""
    env = python.parent.parent
    site = env / VENV_SITE
    if not site.is_dir():
        raise ValueError("Missing trainer environment or incompatible Python")
    versions = {}
    fingerprint = hashlib.sha256()
    fingerprint.update(python.read_bytes())
    fingerprint.update((env / "pyvenv.cfg").read_bytes())
    # RECORD covers installed files. Check names, size and mtime for drift,
    # and hash metadata. Exclude generated bytecode caches.
    for dist in sorted(distributions(path=[str(site)]), key=lambda d: d.name.lower()):
        name = dist.name.lower().replace("_", "-")
        if name in versions:
            raise ValueError(f"Duplicate trainer package {name}")
        versions[name] = dist.version
        fingerprint.update(encode([name, dist.version]).encode())
        for item in sorted(dist.files or [], key=str):
            if item.suffix == ".pyc":
                continue
            path = Path(dist.locate_file(item))
            try:
                stat = path.stat()
                stamp = [str(item), stat.st_size, stat.st_mtime_ns]
            except FileNotFoundError:
                stamp = [str(item), "missing"]
            fingerprint.update(encode(stamp).encode())
            if (
                str(item).endswith((".dist-info/METADATA", ".dist-info/RECORD"))
                and path.is_file()
            ):
                fingerprint.update(path.read_bytes())
    return {
        "versions": versions,
        "fingerprint": fingerprint.hexdigest(),
        "python": sys.version,
    }


def trainer_installation(store, installation_id, device):
    """Resolve a verified, unchanged installation for a frozen plan."""
    if device not in TRAINER_PINS:
        raise ValueError("Select an Unsloth MLX or CUDA device")
    if not installation_id:
        raise ValueError("Select a verified Unsloth trainer installation")
    try:
        item = store.get(installation_id, "installation")
    except (KeyError, ValueError) as exc:
        raise ValueError("Selected trainer installation is unavailable") from exc
    if item.get("role") != "trainer" or item.get("status") != "verified":
        raise ValueError(
            "Selected trainer installation requires successful verification"
        )
    expected = item.get("recipe", {})
    if expected.get("id") != f"unsloth-{device}":
        raise ValueError(
            "Selected trainer installation does not match the requested device"
        )
    current = trainer_recipe(device)
    if not current["supported"]:
        raise ValueError(current["reason"])
    if expected != current or not all(current["wrapper_hashes"].values()):
        raise ValueError("Trainer recipe or launcher changed; reinstall or reverify")
    python = store.root / "installations" / item["id"] / "env" / VENV_PYTHON
    if not python.is_file():
        raise ValueError("Trainer Python is unavailable")
    inventory = _inventory(python)
    if inventory != item.get("inventory"):
        raise ValueError("Trainer environment changed since verification; reverify")
    probe = item["probes"][-1]["result"]
    if device == "cuda":
        visibility = probe.get("cuda_visible_devices_digest")
        if visibility is None:
            raise ValueError("CUDA device visibility has not been verified; reverify")
        if visibility != _cuda_visibility_digest(os.environ):
            raise ValueError(
                "CUDA device visibility changed since verification; reverify"
            )
    return dict(
        id=item["id"],
        python=str(python.absolute()),
        device=device,
        recipe_digest=recipe_digest(current),
        versions=inventory["versions"],
        fingerprint=inventory["fingerprint"],
        probe={
            k: v
            for k, v in probe.items()
            if k
            in (
                "device",
                "name",
                "bfloat16",
                "cuda_version",
                "cuda_visible_devices_digest",
            )
        },
    )


def handle(store, action, p):
    if action == "runtime_recipes":
        return {"items": recipes()}
    if action in ("runtime_preview", "runtime_install"):
        r = _recipe(p["id"])
        review = {"recipe": r, "digest": recipe_digest(r)}
        if action == "runtime_preview":
            return review
        if r.get("supported") is False:
            raise ValueError(r["reason"])
        if r.get("role") == "trainer" and not all(r["wrapper_hashes"].values()):
            raise ValueError("Trainer launcher is missing")
        if p.get("digest") != review["digest"]:
            raise ValueError("Refresh installation preview")
        return store.enqueue(action, review)
    inst = store.get(p["id"], "installation")
    if inst["status"] == "retired":
        raise ValueError("Installation retired")
    if action == "runtime_retire":
        return store.put("installation", {**inst, "status": "retired"}, inst["id"])
    if action == "runtime_score":
        if inst["status"] != "verified":
            raise ValueError("Verification required")
        if inst["role"] != "scorer":
            raise ValueError("Selected installation is not a scorer")
    return store.enqueue(action, {"id": inst["id"], "inputs": p.get("inputs", {})})


def invoke(root, r, inputs):
    if hashlib.sha256((root / "scorer.py").read_bytes()).hexdigest() != r["sha256"]:
        raise ValueError("Installed scorer changed")
    proc = subprocess.run(
        [root / "env" / VENV_PYTHON, "-I", "scorer.py"],
        cwd=root,
        input=encode(inputs),
        capture_output=True,
        text=True,
        env=_platform_environment(),
        timeout=30,
    )
    if proc.returncode:
        raise ValueError(proc.stderr)
    return json.loads(proc.stdout)


def _cuda_visibility_digest(env):
    """Bind the CUDA visibility setting without storing device identifiers."""
    value = env.get("CUDA_VISIBLE_DEVICES")
    payload = b"unset" if value is None else b"set\0" + value.encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _environment(root):
    """Keep library caches and any home-relative state in the installation."""
    env = {
        **_platform_environment(),
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(root / "home"),
        "XDG_CACHE_HOME": str(root / ".cache"),
        "HF_HOME": str(root / ".cache" / "huggingface"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "WANDB_DISABLED": "true",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "UNSLOTH_DISABLE_STATISTICS": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "OMP_NUM_THREADS": "1",
        "UV_CACHE_DIR": os.environ.get("UV_CACHE_DIR", str(root / ".uv-cache")),
    }
    if "CUDA_VISIBLE_DEVICES" in os.environ:
        env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    if os.name == "nt":
        env.update(
            USERPROFILE=env["HOME"],
            LOCALAPPDATA=env["XDG_CACHE_HOME"],
            APPDATA=env["XDG_CACHE_HOME"],
            PYTHONUTF8="1",
        )
    return env


def _run_checked(args, *, cwd, env, timeout, log):
    result = subprocess.run(
        args,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    log.append(result.stdout + result.stderr)
    if result.returncode:
        raise ValueError(
            f"Trainer runtime command failed: {result.stderr.strip()[-2000:]}"
        )
    return result.stdout


def _install_trainer(root, r, uv, log):
    (root / "home").mkdir(exist_ok=True)
    env = _environment(root)
    _run_checked(
        [uv, "venv", "--offline", "--no-project", "--python", sys.executable, "env"],
        cwd=root,
        env=env,
        timeout=120,
        log=log,
    )
    _run_checked(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(root / "env" / VENV_PYTHON),
            *r.get("wheel_sources", []),
            *r["packages"],
        ],
        cwd=root,
        env=env,
        timeout=1800,
        log=log,
    )


def _training_probe(root, python, device, log):
    """Verify the installed trainer can actually optimize and export on this worker."""
    with tempfile.TemporaryDirectory(dir=root, prefix="probe-") as temp:
        work = Path(temp)
        env = _environment(root)

        def run(argv):
            return _run_checked(argv, cwd=work, env=env, timeout=360, log=log)

        run([sys.executable, "-m", "lorafactory.unsloth_fixture", str(work), device])
        run(
            [
                str(python),
                "-I",
                "-u",
                str(Path(__file__).with_name("unsloth_runner.py").resolve()),
                str(work / "unsloth.json"),
            ]
        )
        result = json.loads((work / "result.json").read_text())
        if result["steps"] != 1 or result["backend"] != "unsloth-" + device:
            raise ValueError(
                "Training probe did not complete an update on the selected backend"
            )
        output = run(
            [sys.executable, "-m", "lorafactory.verify_peft", str(work / "train.json")]
        )
        check = json.loads(output.strip().splitlines()[-1])
        if not check["loaded"] or not check["logit_max_abs_delta"] > 0:
            raise ValueError("Trainer did not produce a usable adapter")
        return {
            "fixture": "random-llama",
            "steps": 1,
            "format": check["format"],
            "logit_max_abs_delta": check["logit_max_abs_delta"],
        }


def _probe_trainer(root, r, log):
    wrapper = Path(__file__).parent / f"unsloth_{r['device']}.py"
    if not all(r["wrapper_hashes"].values()):
        raise ValueError("Trainer launcher is missing")
    python = root / "env" / VENV_PYTHON
    if not python.is_file():
        raise ValueError("Trainer Python is unavailable")
    for pin in r["packages"]:
        if "==" not in pin:
            raise ValueError("Trainer recipe contains an unpinned package")

    def check_pins(inventory):
        for pin in r["packages"]:
            name, expected = pin.split("==", 1)
            if inventory["versions"].get(name.lower().replace("_", "-")) != expected:
                raise ValueError(f"Installed package does not match {pin}")

    check_pins(_inventory(python))
    env = _environment(root)
    stdout = _run_checked(
        [str(python), "-I", "-u", str(wrapper), "--probe"],
        cwd=root,
        env=env,
        timeout=120,
        log=log,
    )
    try:
        result = json.loads(stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exc:
        raise ValueError("Trainer probe returned an invalid result") from exc
    if result.get("device") != r["device"]:
        raise ValueError(f"Trainer probe did not verify the {r['device']} device")
    result["training"] = _training_probe(root, python, r["device"], log)
    if r["device"] == "cuda":
        if _cuda_visibility_digest(env) != _cuda_visibility_digest(os.environ):
            raise ValueError(
                "CUDA device visibility changed during verification; retry"
            )
        result["cuda_visible_devices_digest"] = _cuda_visibility_digest(env)
    # Imports can update files such as bytecode or wheel metadata. Freeze the
    # inventory after the actual device and import probe has completed.
    after = _inventory(python)
    check_pins(after)
    return result, after


def execute(store, action, p, job_id):
    if action == "runtime_install":
        r = p["recipe"]
        if _recipe(r["id"]) != r or p.get("digest") != recipe_digest(r):
            raise ValueError("Pinned runtime or host changed")
        item = dict(
            id=uuid.uuid4().hex,
            recipe=r,
            job_id=job_id,
            name=r["name"],
            role=r["role"],
            version=r["version"],
            log=[],
            probes=[],
        )
    else:
        item = store.get(p["id"], "installation")
        if item["status"] == "retired":
            raise ValueError("Installation retired")
        r = item["recipe"]
    root = store.root / "installations" / item["id"]
    if action == "runtime_score":
        if item["status"] != "verified":
            raise ValueError("Verification required")
        return invoke(root, r, p["inputs"])
    try:
        if action == "runtime_install":
            root.mkdir(parents=True)
            uv = shutil.which("uv")
            if not uv:
                raise ValueError("Install uv and add it to PATH")
            if r["role"] == "trainer":
                if not r["supported"]:
                    raise ValueError(r["reason"])
                _install_trainer(root, r, uv, item["log"])
            else:
                result = subprocess.run(
                    [
                        uv,
                        "venv",
                        "--offline",
                        "--no-project",
                        "--python",
                        sys.executable,
                        "env",
                    ],
                    cwd=root,
                    env={
                        **_platform_environment(),
                        "PATH": os.environ["PATH"],
                        "UV_CACHE_DIR": str(root / ".cache"),
                    },
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                item["log"].append(result.stdout + result.stderr)
                if result.returncode:
                    raise ValueError(result.stderr)
                (root / "scorer.py").write_bytes(source())
        if r["role"] == "trainer":
            current = trainer_recipe(r["device"])
            if not current["supported"]:
                raise ValueError(current["reason"])
            if r["packages"] != current["packages"]:
                raise ValueError(
                    "Trainer dependencies changed; install the current recipe"
                )
            probe, inventory = _probe_trainer(root, current, item["log"])
            item["recipe"] = current
            item["inventory"] = inventory
            item["probes"].append(dict(at=time.time(), result=probe))
            item["status"] = "verified"
            return item
        inputs = dict(
            cases=[dict(id=str(i), expected="a") for i in range(3)],
            results=[
                dict(case_id="0", output="a"),
                dict(case_id="1", output="b"),
                dict(case_id="2", status="timeout"),
            ],
            rule={"kind": "exact"},
        )
        probe = invoke(root, r, inputs)
        if probe["task_success"] != 1 / 3 or [c["passed"] for c in probe["cases"]] != [
            True,
            False,
            False,
        ]:
            raise ValueError("Scoring contract failed")
        item["probes"].append(dict(at=time.time(), result=probe))
        item["status"] = "verified"
    except Exception as exc:
        item["log"].append(str(exc))
        item["status"] = "failed"
        raise
    finally:
        if action == "runtime_install" or store.get(item["id"])["status"] != "retired":
            store.put("installation", item, item["id"])
    return item
