"""Compile operator-edited engine templates into a pinned, shell-free argv."""

import hashlib
import os
import re
import shlex
import socket
import subprocess
from pathlib import Path

from .catalog import Catalog, manifest
from .store import encode

HOST = "127.0.0.1"
LLAMA = "${EXECUTABLE} --model ${MODEL} --host ${HOST} --port ${PORT} --alias lf-base"
VLLM = "${EXECUTABLE} serve ${MODEL} --host ${HOST} --port ${PORT} --served-model-name lf-base"
DEFAULTS = {
    "llama.cpp": dict(
        port=18081, base_template=LLAMA, adapter_template=LLAMA + " --lora ${ADAPTER}"
    ),
    "vllm": dict(
        port=18082,
        base_template=VLLM,
        adapter_template=VLLM + " --enable-lora --lora-modules lf-adapter=${ADAPTER}",
    ),
}

# Keep the executable, local inputs, aliases and network binding under application
# control. Only allow tuning options with known arity and bounded value syntax.
_TUNING = {
    "llama.cpp": {
        "--ctx-size": "number",
        "--threads": "number",
        "--threads-batch": "number",
        "--gpu-layers": "layers",
        "--parallel": "number",
        "--batch-size": "number",
        "--ubatch-size": "number",
        "--flash-attn": ("on", "off", "auto"),
        "--no-mmap": None,
        "--mlock": None,
        "--no-warmup": None,
        "--no-webui": None,
        "--metrics": None,
        "--no-context-shift": None,
        "--cache-type-k": "type",
        "--cache-type-v": "type",
    },
    "vllm": {
        "--max-model-len": "number",
        "--max-lora-rank": "number",
        "--max-num-seqs": "number",
        "--max-num-batched-tokens": "number",
        "--kv-cache-memory-bytes": "bytes",
        "--tensor-parallel-size": "number",
        "--gpu-memory-utilization": "fraction",
        "--enforce-eager": None,
        "--disable-log-requests": None,
        "--enable-prefix-caching": None,
        "--no-enable-prefix-caching": None,
        "--dtype": ("auto", "half", "float16", "bfloat16", "float", "float32"),
        "--generation-config": ("vllm", "auto"),
        "--kv-cache-dtype": "type",
    },
}
_ALIASES = {
    "-m": "--model",
    "-c": "--ctx-size",
    "-ngl": "--gpu-layers",
    "--n-gpu-layers": "--gpu-layers",
    "-t": "--threads",
    "-np": "--parallel",
    "-b": "--batch-size",
    "-ub": "--ubatch-size",
}
_VAR = re.compile(r"\$\{([A-Z]+)\}")


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def _valid(rule, value):
    if rule == "bytes":
        return bool(re.fullmatch(r"[1-9][0-9]{0,14}", value))
    if rule == "number":
        return bool(re.fullmatch(r"[0-9]{1,10}", value))
    if rule == "layers":
        return value in ("all", "auto", "-1") or _valid("number", value)
    if rule == "type":
        return bool(re.fullmatch(r"[a-z][a-z0-9_]{0,31}", value))
    if rule == "fraction":
        return (
            bool(re.fullmatch(r"(?:0?\.\d+|1(?:\.0+)?)", value))
            and 0 < float(value) <= 1
        )
    return value in rule


def compile_argv(engine, template, variables):
    if (
        not isinstance(template, str)
        or len(template) > 4096
        or any(c in template for c in "\x00\r\n")
    ):
        raise ValueError("Use a single launch command of up to 4096 characters")
    words = shlex.split(template)
    prefix = ["${EXECUTABLE}"]
    required = {"--host": "${HOST}", "--port": "${PORT}"}
    if engine == "llama.cpp":
        required.update({"--model": "${MODEL}", "--alias": "lf-base"})
        if "ADAPTER" in variables:
            required["--lora"] = "${ADAPTER}"
    else:
        prefix.extend(["serve", "${MODEL}"])
        required["--served-model-name"] = "lf-base"
        if "ADAPTER" in variables:
            required.update(
                {"--enable-lora": None, "--lora-modules": "lf-adapter=${ADAPTER}"}
            )
    if words[: len(prefix)] != prefix:
        raise ValueError("The command must start with " + " ".join(prefix))
    seen = set()
    tokens = iter(words[len(prefix) :])
    for word in tokens:
        key = _ALIASES.get(word, word) if engine == "llama.cpp" else word
        if key in seen:
            raise ValueError(f"Duplicate engine option {word}")
        seen.add(key)
        if key in required:
            expected = required[key]
            if expected is not None and next(tokens, None) != expected:
                raise ValueError(
                    f"Use {word} {expected} so the reviewed launch stays pinned"
                )
        elif key in _TUNING[engine]:
            rule = _TUNING[engine][key]
            if rule is not None and not _valid(rule, next(tokens, "")):
                raise ValueError(f"Invalid value for {word}")
        else:
            raise ValueError(
                f"Unsupported engine option or variable {word}. Use the template for the selected inputs."
            )
    for key in required.keys() - seen:
        raise ValueError(f"Missing required launch option {key}")
    # Split before replacing variables. Filenames containing spaces, quotes or
    # dollar signs are always passed literally, including on Windows.
    return [_VAR.sub(lambda m: variables[m[1]], word) for word in words]


def check_port(port):
    if type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError("Choose a port between 1024 and 65535")
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
            if os.name == "nt":
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((HOST, port))
    except OSError as exc:
        raise ValueError(
            f"Port {port} on {HOST} is unavailable. Choose another port. {exc}"
        ) from exc


def _asset(catalog, uid, kind, engine, *, verify):
    asset = catalog.get_asset(uid)
    if asset["kind"] != kind:
        raise ValueError(f"Choose a catalogue {kind}")
    replica = next((r for r in asset["replicas"] if r["status"] == "verified"), None)
    if replica is None:
        raise ValueError(f"No verified {kind} replica. Verify it in Library.")
    path = Path(replica["path"])
    if not path.is_absolute() or not path.exists() or path.is_symlink():
        raise ValueError(f"Unavailable {kind} path. Verify it in Library.")
    # Catalog.verify writes new status and timestamps, which a preview must not do.
    if verify and manifest(path)["digest"] != asset["manifest_digest"]:
        raise ValueError(
            f"Catalogue {kind} changed. Verify it in Library and review again."
        )
    if engine == "llama.cpp":
        files = (
            [
                path / f["path"]
                for f in asset["manifest"]["files"]
                if Path(f["path"]).suffix.lower() == ".gguf"
            ]
            if path.is_dir()
            else [path]
        )
        if (
            len(files) != 1
            or files[0].suffix.lower() != ".gguf"
            or not files[0].is_file()
        ):
            raise ValueError(
                f"llama.cpp requires a single GGUF {kind} file. Import that file separately."
            )
        path = files[0]
        if "," in str(path):
            raise ValueError("llama.cpp paths must not contain a comma")
    elif kind == "model":
        if not (path / "config.json").is_file() or not any(path.glob("*.safetensors")):
            raise ValueError(
                "vLLM needs a local model directory with config.json and safetensors weights"
            )
    elif not all(
        (path / f).is_file()
        for f in ("adapter_config.json", "adapter_model.safetensors")
    ):
        raise ValueError(
            "vLLM needs a PEFT directory with adapter_config.json and adapter_model.safetensors"
        )
    return asset, replica["id"], str(path)


def plan_server(store, p, *, verify=True):
    from .engine_installs import verified_installation

    installation = verified_installation(store, p["installation_id"])
    engine = installation["engine"]
    if engine not in DEFAULTS:
        raise ValueError("Unknown inference engine")
    name = p["name"].strip()
    if not name or len(name) > 100:
        raise ValueError("Give the server a name of 1 to 100 characters")
    port = p["port"]
    if type(port) is not int or not 1024 <= port <= 65535:
        raise ValueError("Choose a port between 1024 and 65535")
    if p.get("host", HOST) != HOST:
        raise ValueError(f"Engine servers are restricted to {HOST}")
    catalog = Catalog(store)
    model, model_replica, model_path = _asset(
        catalog, p["model_id"], "model", engine, verify=verify
    )
    variables = dict(
        EXECUTABLE=installation["executable"],
        MODEL=model_path,
        HOST=HOST,
        PORT=str(port),
    )
    adapter_id = p.get("adapter_id") or None
    adapter_digest = adapter_replica = None
    if adapter_id:
        adapter, adapter_replica, variables["ADAPTER"] = _asset(
            catalog, adapter_id, "adapter", engine, verify=verify
        )
        meta = adapter["metadata"]
        base = meta.get("target_base_id") or meta.get("target_base")
        if not base:
            raise ValueError(
                "Bind the adapter to its exact target base in Library before launching"
            )
        if base != model["id"] or meta.get("target_base_digest") not in (
            None,
            model["manifest_digest"],
        ):
            raise ValueError(
                "The adapter is bound to a different target base or revision"
            )
        adapter_digest = adapter["manifest_digest"]
    template = p.get("template")
    if template is None:
        template = DEFAULTS[engine][
            "adapter_template" if adapter_id else "base_template"
        ]
    argv = compile_argv(engine, template, variables)
    if engine == "llama.cpp":
        layers = next(
            (
                argv[i + 1]
                for i, word in enumerate(argv)
                if _ALIASES.get(word, word) == "--gpu-layers"
            ),
            None,
        )
        if installation["target"] == "cpu":
            if layers is None:
                argv.extend(["--gpu-layers", "0"])
            elif layers != "0":
                raise ValueError("CPU launches require zero GPU layers")
        elif layers is not None and layers.isdigit() and int(layers) == 0:
            raise ValueError("Choose the CPU target to disable accelerator offloading")
    return dict(
        name=name,
        engine=engine,
        installation_id=installation["id"],
        tag=installation["tag"],
        target=installation["target"],
        fingerprint=installation["fingerprint"],
        model_id=model["id"],
        model_digest=model["manifest_digest"],
        model_replica=model_replica,
        adapter_id=adapter_id,
        adapter_digest=adapter_digest,
        adapter_replica=adapter_replica,
        host=HOST,
        port=port,
        template=template,
        endpoint=f"http://{HOST}:{port}",
        directory=installation["directory"],
        variables=variables,
        argv=argv,
        model_alias="lf-base",
        adapter_alias="lf-adapter" if adapter_id else None,
        command=subprocess.list2cmdline(argv) if os.name == "nt" else shlex.join(argv),
        visibility=digest(
            {
                k: os.environ.get(k)
                for k in (
                    "CUDA_VISIBLE_DEVICES",
                    "HIP_VISIBLE_DEVICES",
                    "ROCR_VISIBLE_DEVICES",
                )
            }
        ),
    )
