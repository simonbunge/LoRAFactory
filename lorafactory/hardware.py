"""Inventory the worker host without importing accelerator frameworks.

Detection reports what host tools can establish. The backend's own probe still
has to verify an accelerator before a training or inference process uses it.
"""

import csv
import json
import os
import platform
import shutil
import subprocess
import time
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import psutil


def _command(*args):
    executable = shutil.which(args[0])
    if not executable:
        return ""
    try:
        result = subprocess.run(
            [executable, *args[1:]],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=4,
            check=False,
        )
        return result.stdout if result.returncode == 0 else ""
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _visible(rows, variable):
    """Respect process visibility without substituting a hidden accelerator."""
    value = os.environ.get(variable)
    if value is None:
        return rows
    wanted = [part.strip() for part in value.split(",") if part.strip()]
    if not wanted or "-1" in wanted:
        return []
    # UUID prefix matching is supported by CUDA. MIG identifiers represent
    # separate resources and are left unreported until they can be enumerated.
    chosen = []
    for item in wanted:
        found = [
            r
            for r in rows
            if item == str(r["index"])
            or (item.startswith("GPU-") and str(r["id"]).startswith(item))
        ]
        if len(found) != 1 or found[0] in chosen:
            return []
        chosen.append(found[0])
    return chosen


def _nvidia():
    result = _command(
        "nvidia-smi",
        "--query-gpu=index,uuid,name,memory.total,memory.free,driver_version",
        "--format=csv,noheader,nounits",
    )
    devices = []
    for row in csv.reader(result.splitlines(), skipinitialspace=True):
        if len(row) != 6:
            continue
        try:
            index, ident, name, total, free, driver = (v.strip() for v in row)
            total = int(total) * 1024**2 if total.isdecimal() else None
            free = int(free) * 1024**2 if free.isdecimal() else None
            devices.append(
                dict(
                    index=int(index),
                    id=ident,
                    name=name,
                    backend="cuda",
                    memory=total,
                    memory_free=free,
                    memory_type="dedicated",
                    driver=driver,
                )
            )
        except ValueError:
            continue
    return _visible(devices, "CUDA_VISIBLE_DEVICES")


def _rocm():
    raw = _command(
        "rocm-smi",
        "--showproductname",
        "--showmeminfo",
        "vram",
        "--showdriverversion",
        "--json",
    )
    try:
        cards = json.loads(raw)
    except (TypeError, ValueError):
        return []
    if not isinstance(cards, dict):
        return []
    devices = []
    for key, value in sorted(cards.items()):
        if (
            not key.startswith("card")
            or not key[4:].isdigit()
            or not isinstance(value, dict)
        ):
            continue
        try:
            total = int(value["VRAM Total Memory (B)"])
            used = int(value.get("VRAM Total Used Memory (B)", 0))
        except (KeyError, ValueError, TypeError):
            continue
        index = int(key[4:])
        devices.append(
            dict(
                index=index,
                id="rocm:" + str(index),
                name=str(value.get("Card series") or value.get("Card model") or key),
                backend="rocm",
                memory=total,
                memory_free=max(0, total - used),
                memory_type="dedicated",
                driver=value.get("Driver version"),
            )
        )
    for env in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES"):
        devices = _visible(devices, env)
    return devices


def _apple(memory):
    if platform.system() != "Darwin" or platform.machine().lower() not in (
        "arm64",
        "aarch64",
    ):
        return []
    try:
        result = json.loads(_command("system_profiler", "SPDisplaysDataType", "-json"))
    except (TypeError, ValueError):
        return []
    cards = result.get("SPDisplaysDataType", []) if isinstance(result, dict) else []
    devices = []
    for card in cards:
        if (
            not isinstance(card, dict)
            or card.get("spdisplays_metal") != "spdisplays_supported"
        ):
            continue
        name = str(card.get("sppci_model") or card.get("_name") or "")
        # Apple Silicon unified memory is shared between host and GPU. Never
        # advertise it as separate VRAM or add it to the system RAM amount.
        if (
            "apple" not in name.lower()
            and "apple" not in str(card.get("spdisplays_vendor", "")).lower()
        ):
            continue
        devices.append(
            dict(
                index=len(devices),
                id="metal:" + str(len(devices)),
                name=name,
                backend="metal",
                memory=memory,
                memory_free=None,
                memory_type="unified",
                driver=None,
            )
        )
    return devices


def _cpu_name():
    name = platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", "")
    if platform.system() == "Darwin":
        name = _command("sysctl", "-n", "machdep.cpu.brand_string").strip() or name
    elif platform.system() == "Linux":
        try:
            for line in (
                Path("/proc/cpuinfo")
                .read_text(encoding="utf-8", errors="replace")
                .splitlines()
            ):
                key, separator, value = line.partition(":")
                if separator and key.strip().lower() in ("model name", "hardware"):
                    name = value.strip()
                    break
        except OSError:
            pass
    return name or None


@lru_cache(maxsize=1)
def _installed_packages():
    packages = {}
    for package in (
        "lorafactory",
        "torch",
        "mlx",
        "unsloth",
        "vllm",
        "vllm-metal",
        "llama-cpp-python",
    ):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            pass
    return packages


@lru_cache(maxsize=1)
def _fixed():
    mem = psutil.virtual_memory().total
    return dict(
        cpu=dict(
            model=_cpu_name(),
            logical=os.cpu_count() or 0,
            physical=psutil.cpu_count(logical=False),
        ),
        os=dict(
            system=platform.system(),
            release=platform.release(),
            version=platform.version(),
            architecture=platform.machine(),
        ),
        runtimes=_installed_packages(),
        total_memory=mem,
    )


_accelerator_cache = {"time": 0, "visibility": None, "devices": []}


def accelerators(refresh=False):
    """Cache vendor queries so regular heartbeats remain inexpensive."""
    visibility = tuple(
        os.environ.get(key)
        for key in (
            "CUDA_VISIBLE_DEVICES",
            "HIP_VISIBLE_DEVICES",
            "ROCR_VISIBLE_DEVICES",
        )
    )
    now = time.monotonic()
    if (
        refresh
        or visibility != _accelerator_cache["visibility"]
        or now - _accelerator_cache["time"] >= 30
    ):
        devices = _nvidia() + _rocm() + _apple(_fixed()["total_memory"])
        _accelerator_cache.update(time=now, visibility=visibility, devices=devices)
    return [dict(device) for device in _accelerator_cache["devices"]]


def inventory(store):
    fixed = _fixed()
    ram = psutil.virtual_memory()
    disk = shutil.disk_usage(store.root)
    devices = accelerators()
    cpu = dict(fixed["cpu"])
    if str(cpu.get("model") or "").lower() in ("", "arm", "arm64", "aarch64"):
        apple = next(
            (item["name"] for item in devices if item["backend"] == "metal"), None
        )
        if apple:
            cpu["model"] = apple
    installations = []
    for kind in ("installation", "engine_installation"):
        for item in store.list(kind):
            if item.get("status") not in ("verified", "available"):
                continue
            installations.append(
                {
                    key: item[key]
                    for key in (
                        "id",
                        "kind",
                        "name",
                        "engine",
                        "tag",
                        "target",
                        "version",
                        "status",
                        "recipe",
                    )
                    if key in item
                }
            )
    installations.sort(key=lambda item: item["id"])
    reservations = []
    import json

    with store.db() as db:
        running = db.execute("""SELECT id,json_extract(payload,'$.resources') FROM jobs
          WHERE status='running' AND worker='local' AND json_type(payload,'$.resources')='object'""").fetchall()
    for uid, resources in running:
        reservations.append(dict(kind="job", id=uid, resources=json.loads(resources)))
    for server in store.list("engine_server"):
        if server.get("status") in ("starting", "running"):
            resources = {"gpu": 0 if server.get("target") == "cpu" else 1}
            reservations.append(
                dict(kind="engine_server", id=server["id"], resources=resources)
            )
    gpu_reserved = sum(
        r["resources"].get("gpu", 0)
        for r in reservations
        if isinstance(r["resources"].get("gpu", 0), (int, float))
        and not isinstance(r["resources"].get("gpu", 0), bool)
        and r["resources"].get("gpu", 0) > 0
    )
    return dict(
        cpu=cpu,
        os=dict(fixed["os"]),
        runtimes=dict(fixed["runtimes"]),
        accelerators=devices,
        installations=installations,
        capacity=dict(
            cpu=fixed["cpu"]["logical"],
            disk=disk.free,
            ram=ram.available,
            gpu=max(0, len(devices) - gpu_reserved),
        ),
        telemetry=dict(
            memory_available=ram.available,
            disk_available=disk.free,
            disk_total=disk.total,
            gpu=[dict(id=d["id"], memory_free=d["memory_free"]) for d in devices],
        ),
        reservations=reservations,
    )


def stable(meta):
    """Return fingerprint inputs without heartbeat or changing free resources."""
    keys = (
        "name",
        "platform",
        "arch",
        "python",
        "isolation",
        "memory",
        "cpu",
        "os",
        "runtimes",
        "installations",
    )
    result = {key: meta[key] for key in keys if key in meta}
    result["accelerators"] = [
        {key: value for key, value in device.items() if key != "memory_free"}
        for device in meta.get("accelerators", [])
    ]
    return result


def eligible(meta, requirements):
    """Explain resource or device requirements a worker does not satisfy.

    Resource counts and byte quantities use the existing capacity names.
    ``backend`` or ``device`` pins an accelerator backend. GPU memory is a
    per-device byte requirement. Unknown facts cannot satisfy a requirement.
    """
    if not isinstance(requirements, dict):
        return ["Invalid resource requirements"]
    reasons = []
    capacity = meta.get("capacity") or {}
    for key in ("cpu", "ram", "disk", "gpu"):
        needed = requirements.get(key, 0)
        if (
            isinstance(needed, bool)
            or not isinstance(needed, (int, float))
            or needed < 0
        ):
            reasons.append("Invalid " + key + " requirement")
        elif needed and (
            not isinstance(capacity.get(key), (int, float)) or capacity[key] < needed
        ):
            reasons.append("Insufficient " + key + " capacity")
    requested_os = requirements.get("platform")
    system = (meta.get("os") or {}).get("system") or meta.get("platform", "")
    if requested_os and not str(system).lower().startswith(str(requested_os).lower()):
        reasons.append("Requires " + str(requested_os) + " platform")
    backend = requirements.get("backend") or requirements.get("device")
    aliases = {"mlx": "metal", "mps": "metal", "hip": "rocm"}
    backend = (
        aliases.get(str(backend).lower(), str(backend).lower()) if backend else None
    )
    requested_ids = requirements.get("accelerator_ids") or []
    if not isinstance(requested_ids, list):
        return reasons + ["Invalid accelerator IDs"]
    devices = meta.get("accelerators") or []
    if backend and backend not in ("cpu", "cuda", "metal", "rocm"):
        reasons.append("Unknown accelerator backend " + backend)
    elif backend and backend != "cpu":
        devices = [item for item in devices if item.get("backend") == backend]
        if not devices:
            reasons.append("Requested " + backend + " accelerator is unavailable")
        elif capacity.get("gpu", 0) < 1:
            reasons.append("Requested " + backend + " accelerator is reserved")
    if requested_ids:
        present = {item.get("id") for item in devices}
        for ident in requested_ids:
            if ident not in present:
                reasons.append(
                    "Requested accelerator " + str(ident) + " is unavailable"
                )
        devices = [item for item in devices if item.get("id") in requested_ids]
    if backend != "cpu" and (backend or requested_ids):
        for entry in meta.get("reservations") or []:
            resources = entry.get("resources") or {}
            if not resources.get("gpu"):
                continue
            assigned = resources.get("accelerator_ids")
            if not isinstance(assigned, list) or not assigned:
                reasons.append(
                    "Accelerator reservation has no device identity, so availability cannot be verified"
                )
                break
            if any(item.get("id") in assigned for item in devices):
                reasons.append("Requested accelerator is reserved")
                break
    needed = requirements.get("gpu_memory", 0)
    if isinstance(needed, bool) or not isinstance(needed, (int, float)) or needed < 0:
        reasons.append("Invalid GPU memory requirement")
    elif needed:
        if backend == "cpu":
            reasons.append("CPU execution cannot satisfy GPU memory requirements")

        # For unified memory, compare against available system RAM and never
        # count the same memory as independent device capacity.
        def available(device):
            if device.get("memory_type") == "unified":
                return capacity.get("ram", 0)
            value = device.get("memory_free")
            return value if isinstance(value, (int, float)) else 0

        if not any(available(device) >= needed for device in devices):
            reasons.append("Insufficient available accelerator memory")
        if any(d.get("memory_type") == "unified" for d in devices):
            cpu_ram = requirements.get("ram", 0)
            if isinstance(cpu_ram, (int, float)) and cpu_ram + needed > capacity.get(
                "ram", 0
            ):
                reasons.append(
                    "Insufficient shared unified memory for combined RAM and GPU requirements"
                )
    return reasons
