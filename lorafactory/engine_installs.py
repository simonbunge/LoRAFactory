"""Review and install exact upstream engine releases in the workspace."""

import contextlib
import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import uuid
import zipfile
from pathlib import Path, PurePosixPath, PureWindowsPath
from urllib.parse import quote

import httpx

from .runtimes import VENV_PYTHON, _inventory, _platform_environment
from .store import encode

ACTIONS = {
    "engine_releases": "read",
    "engine_install_preview": "read",
    "engine_pin_release": "admin",
    "engine_install": "admin",
}
PROJECTS = {"llama.cpp": "ggml-org/llama.cpp", "vllm": "vllm-project/vllm"}
TAG = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+\-]{0,100}$")
SHA256 = re.compile(r"^sha256:([a-f0-9]{64})$")
MAX_ASSET = 4 * 1024**3
MAX_EXPANDED = 12 * 1024**3


def _get(url):
    try:
        response = httpx.get(
            url,
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": "LoRAFactory",
            },
            timeout=30,
            follow_redirects=True,
        )
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status in (403, 429):
            raise ValueError(
                "GitHub denied the request or its rate limit was reached. Retry later."
            ) from exc
        if status == 404:
            raise ValueError("GitHub could not find the requested release.") from exc
        raise ValueError(f"GitHub release lookup failed with HTTP {status}.") from exc
    except httpx.TimeoutException as exc:
        raise ValueError(
            "GitHub release lookup timed out. Check connectivity and retry."
        ) from exc
    except httpx.RequestError as exc:
        raise ValueError(
            "GitHub release lookup failed. Check connectivity and retry."
        ) from exc


def _host():
    machine = platform.machine().lower()
    arch = (
        "x64"
        if machine in ("x86_64", "amd64")
        else "arm64"
        if machine in ("arm64", "aarch64")
        else machine
    )
    return platform.system(), arch


def targets(engine):
    system, arch = _host()
    is_mac = system == "Darwin" and arch == "arm64"
    is_mac_x64 = system == "Darwin" and arch == "x64"
    is_linux = system == "Linux" and arch in ("x64", "arm64")
    is_windows = system == "Windows" and arch in ("x64", "arm64")
    entries = []

    def add(id, label, supported, reason):
        entries.append(
            dict(
                id=id,
                label=label,
                supported=supported,
                reason=None if supported else reason,
            )
        )

    if engine == "llama.cpp":
        add("metal", "Apple Metal", is_mac, "Requires macOS on Apple Silicon")
        add(
            "cpu",
            "CPU",
            is_linux or is_windows or is_mac or is_mac_x64,
            "No reviewed binary for this operating system and architecture",
        )
        add(
            "cuda12",
            "NVIDIA CUDA 12",
            is_linux and arch == "x64" or is_windows and arch == "x64",
            "Requires Linux or Windows x86-64 and NVIDIA CUDA 12",
        )
        add(
            "cuda13",
            "NVIDIA CUDA 13",
            is_linux or is_windows,
            "Requires Linux or Windows with NVIDIA CUDA 13",
        )
        add(
            "vulkan",
            "Vulkan",
            is_linux or is_windows,
            "Requires Linux or Windows with a Vulkan device",
        )
        default = (
            "metal" if is_mac else "cpu" if is_linux or is_windows or is_mac_x64 else ""
        )
    elif engine == "vllm":
        add(
            "metal",
            "Apple Metal",
            is_mac,
            "Requires macOS 15 or later on Apple Silicon and a matching vLLM-Metal release",
        )
        add("cuda", "NVIDIA CUDA", is_linux, "Requires Linux and an NVIDIA CUDA device")
        add(
            "cpu",
            "CPU",
            is_linux or is_mac,
            "Prebuilt vLLM CPU wheels require Linux or Apple Silicon macOS",
        )
        default = "metal" if is_mac else "cuda" if is_linux else ""
    else:
        raise ValueError("Unknown engine")
    return entries, default


def releases(engine, page=1):
    project = PROJECTS.get(engine)
    if not project:
        raise ValueError("Unknown engine")
    if type(page) is not int or page < 1 or page > 10000:
        raise ValueError("Page must be a positive integer")
    entries = _get(
        f"https://api.github.com/repos/{project}/releases?per_page=100&page={page}"
    )
    if not isinstance(entries, list):
        raise ValueError("Unexpected GitHub release response")
    choices = [
        dict(
            tag=x["tag_name"],
            name=x.get("name") or x["tag_name"],
            url=x.get("html_url", f"https://github.com/{project}/releases"),
            prerelease=bool(x.get("prerelease")),
        )
        for x in entries
        if x.get("tag_name") and not x.get("draft")
    ]
    options, default = targets(engine)
    return dict(
        items=choices,
        page=page,
        has_more=len(entries) == 100,
        targets=options,
        default_target=default,
    )


def _release(project, tag):
    if not isinstance(tag, str) or not TAG.fullmatch(tag):
        raise ValueError("Invalid exact release tag")
    result = _get(
        f"https://api.github.com/repos/{project}/releases/tags/{quote(tag, safe='')}"
    )
    if result.get("tag_name") != tag or result.get("draft"):
        raise ValueError("Selected release is unavailable")
    return result


def _asset(item, project, tag):
    name = item.get("name", "")
    url = item.get("browser_download_url", "")
    digest = SHA256.fullmatch(item.get("digest") or "")
    prefix = f"https://github.com/{project}/releases/download/{quote(tag, safe='')}/"
    if (
        not name
        or "/" in name
        or "\\" in name
        or not url.startswith(prefix)
        or url[len(prefix) :] != quote(name, safe="")
        or (not digest and (item.get("digest") or type(item.get("id")) is not int))
    ):
        raise ValueError(
            "Release asset has no usable GitHub SHA-256 digest or trusted download URL"
        )
    size = item.get("size")
    if not isinstance(size, int) or size <= 0 or size > MAX_ASSET:
        raise ValueError("Release asset is empty or exceeds the download limit")
    if not digest:
        # Older releases predate GitHub's checksums. Pin the asset identity
        # before offering a separate, explicit download for local hashing.
        return dict(
            name=name,
            url=url,
            sha256=None,
            size=size,
            asset_id=item["id"],
            updated_at=item.get("updated_at"),
        )
    return dict(name=name, url=url, sha256=digest.group(1), size=size)


def _find_asset(release, pattern, project, tag):
    matches = [
        x for x in release.get("assets", []) if re.fullmatch(pattern, x.get("name", ""))
    ]
    if not matches:
        raise ValueError(
            "This release does not provide a matching binary for the selected target"
        )

    # Pick a matching CUDA major explicitly. Point release changes are captured
    # in the frozen review and the downloaded bytes are checked against GitHub.
    def key(x):
        return [int(z) if z.isdigit() else z for z in re.split(r"(\d+)", x["name"])]

    return _asset(sorted(matches, key=key)[-1], project, tag)


def _llama_assets(release, tag, target, system, arch):
    escaped = re.escape(tag)
    if target == "metal":
        suffix = r"macos-arm64\.(?:tar\.gz|zip)"
    elif target == "cpu" and system == "Darwin":
        suffix = rf"macos-{arch}\.(?:tar\.gz|zip)"
    elif target == "cpu" and system == "Linux":
        suffix = rf"ubuntu-{arch}\.(?:tar\.gz|zip)"
    elif target == "cpu":
        suffix = rf"win-(?:cpu-|avx-|msvc-)?{arch}\.zip"
    elif target == "vulkan":
        osname = "ubuntu" if system == "Linux" else "win"
        suffix = rf"{osname}-vulkan-{arch}\.(?:tar\.gz|zip)"
    else:
        osname = "ubuntu" if system == "Linux" else "win"
        major = target[-2:]
        suffix = rf"{osname}-cuda-(?:cu)?{major}(?:\.\d+)?-{arch}\.(?:tar\.gz|zip)"
    project = PROJECTS["llama.cpp"]
    main = _find_asset(release, rf"llama-{escaped}-bin-{suffix}", project, tag)
    result = [main]
    if target.startswith("cuda"):
        basename = main["name"].removeprefix(f"llama-{tag}-bin-")
        basename = basename.replace("-cuda-cu", "-cu")
        runtime_pattern = rf"cudart-llama-(?:{escaped}-)?bin-{re.escape(basename)}"
        result.append(_find_asset(release, runtime_pattern, project, tag))
    return result


def _wheel(release, project, tag, pattern):
    return _find_asset(release, pattern, project, tag)


def _vllm_assets(release, tag, target, arch):
    version = tag.removeprefix("v")
    if not re.fullmatch(r"\d+\.\d+\.\d+(?:[A-Za-z0-9.]+)?", version):
        raise ValueError("This vLLM GitHub tag is not a supported wheel version")
    project = PROJECTS["vllm"]
    system, _ = _host()
    platform_part = (
        "macosx_.*_arm64"
        if system == "Darwin"
        else rf"manylinux(?:_\d+_\d+|1|2010|2014)_{'x86_64' if arch == 'x64' else 'aarch64'}"
    )
    if target == "metal":
        from .engine_metal import resolve

        return resolve(release, tag, _release, _wheel)
    local = r"\+cpu" if target == "cpu" else r"(?:\+cu\d+)?"
    py = f"cp{sys.version_info.major}{sys.version_info.minor}"
    pattern = rf"vllm-{re.escape(version)}{local}-(?:cp3\d+-abi3|{py}-{py})-{platform_part}\.whl"
    return [_wheel(release, project, tag, pattern)]


def preview(store, engine, tag, target):
    if engine not in PROJECTS or not isinstance(tag, str) or not TAG.fullmatch(tag):
        raise ValueError("Choose a supported engine and exact GitHub release tag")
    option = next((x for x in targets(engine)[0] if x["id"] == target), None)
    if not option:
        raise ValueError("Unknown engine target")
    system, arch = _host()
    directory = (
        store.root
        / "engines"
        / ("llama-cpp" if engine == "llama.cpp" else "vllm")
        / tag
        / target
    )
    source = f"https://github.com/{PROJECTS[engine]}/releases/tag/{quote(tag, safe='')}"
    plan = dict(
        engine=engine,
        tag=tag,
        target=target,
        supported=option["supported"],
        reason=option["reason"],
        source_url=source,
        directory=str(directory),
        prerequisites=[
            "Network access to the official release",
            "A compatible local worker",
        ],
        isolation="Separate application-managed native directory with host filesystem and device access",
        commands=[],
        assets=[],
        system=system,
        architecture=arch,
    )
    if target in ("metal", "cpu") and engine == "vllm" and system == "Darwin":
        try:
            supported_os = int(platform.mac_ver()[0].split(".")[0]) >= 15
        except ValueError:
            supported_os = False
        if not supported_os:
            plan.update(
                supported=False, reason="vLLM on macOS requires macOS 15 or later"
            )
    if option["supported"] and plan["supported"]:
        try:
            release = _release(PROJECTS[engine], tag)
            plan["assets"] = (
                _llama_assets(release, tag, target, system, arch)
                if engine == "llama.cpp"
                else _vllm_assets(release, tag, target, arch)
            )
            for asset in plan["assets"]:
                if asset["sha256"] is not None:
                    continue
                pin = next(
                    (r for r in store.list("engine_asset_pin") if r["source"] == asset),
                    None,
                )
                if pin:
                    asset.update(sha256=pin["sha256"], checksum_source="local")
                else:
                    plan.update(
                        supported=False,
                        needs_checksums=True,
                        reason="GitHub supplies no SHA-256 digest for one or more files in this release.",
                    )
        except (ValueError, httpx.HTTPError) as exc:
            plan.update(
                supported=False,
                reason=f"Could not resolve this exact release for the selected target: {exc}",
            )
    if engine == "llama.cpp":
        plan["commands"] = [
            "Download and verify the listed upstream archive(s)",
            "Extract to a private directory",
            "Run llama-server --version",
        ]
    else:
        plan["prerequisites"] += [
            "uv",
            "A Python version compatible with the selected wheel",
            "PyPI access for dependencies",
        ]
        plan["commands"] = [
            "Download and verify the selected vLLM wheel"
            + (" and matching vLLM-Metal wheel" if target == "metal" else ""),
            "Create a private uv environment",
            "Install the reviewed wheels and dependencies",
            "Run vllm --version",
        ]
        if target == "metal":
            plan["prerequisites"].append(
                "The matched vLLM-Metal wheel may require exact PyTorch CPU packages from download.pytorch.org"
            )
            plan["commands"].insert(
                -1,
                "Apply any validated PyTorch pins packaged in the reviewed Metal wheel",
            )
    if target.startswith("cuda"):
        plan["prerequisites"].append("An NVIDIA GPU and compatible CUDA driver")
    digest = hashlib.sha256(encode(plan).encode()).hexdigest()
    return dict(plan=plan, digest=digest)


def handle(store, action, p):
    if action == "engine_releases":
        return releases(p.get("engine"), p.get("page", 1))
    if action in ("engine_install_preview", "engine_pin_release", "engine_install"):
        review = preview(store, p.get("engine"), p.get("tag"), p.get("target"))
        if action == "engine_install_preview":
            return review
        if p.get("digest") != review["digest"]:
            raise ValueError("Refresh installation preview")
        if action == "engine_pin_release":
            if not review["plan"].get("needs_checksums"):
                raise ValueError("This release does not require a local checksum")
            return store.enqueue(action, review)
        if not review["plan"]["supported"]:
            raise ValueError(review["plan"]["reason"])
        directory = _managed_path(store, review["plan"])
        if directory.exists() or any(
            i.get("directory") == str(directory) and i.get("status") == "verified"
            for i in store.list("engine_installation")
        ):
            raise ValueError("This engine release and target are already installed")
        return store.enqueue(action, review)
    raise ValueError("Unknown engine installation action")


def _download(asset, path=None):
    with httpx.stream(
        "GET",
        asset["url"],
        headers={"User-Agent": "LoRAFactory"},
        timeout=120,
        follow_redirects=True,
    ) as response:
        response.raise_for_status()
        h = hashlib.sha256()
        size = 0
        with path.open("xb") if path is not None else contextlib.nullcontext() as out:
            for block in response.iter_bytes():
                size += len(block)
                if size > asset["size"] or size > MAX_ASSET:
                    raise ValueError("Release download exceeded its reviewed size")
                h.update(block)
                if out is not None:
                    out.write(block)
        if size != asset["size"] or (
            path is not None and h.hexdigest() != asset["sha256"]
        ):
            raise ValueError(
                "Release download failed its reviewed SHA-256 or size check"
            )
        return h.hexdigest()


def _safe_tar(path, dest):
    with tarfile.open(path, "r:*") as archive:
        total = 0
        for member in archive.getmembers():
            total += max(member.size, 0)
            if (
                total > MAX_EXPANDED
                or member.isdev()
                or member.isfifo()
                or member.islnk()
            ):
                raise ValueError(
                    "Archive contains an unsupported entry or exceeds the extraction limit"
                )
        archive.extractall(dest, filter="data")


def _safe_zip(path, dest):
    with zipfile.ZipFile(path) as archive:
        total = 0
        for member in archive.infolist():
            total += member.file_size
            name = PurePosixPath(member.filename)
            if (
                total > MAX_EXPANDED
                or name.is_absolute()
                or PureWindowsPath(member.filename).is_absolute()
                or PureWindowsPath(member.filename).drive
                or ".." in name.parts
                or "\\" in member.filename
                or (member.external_attr >> 16) & 0o170000 == 0o120000
            ):
                raise ValueError(
                    "Archive contains an unsafe entry or exceeds the extraction limit"
                )
        archive.extractall(dest)


def _fingerprint(root, engine):
    h = hashlib.sha256()
    if engine == "vllm":
        python = root / "env" / VENV_PYTHON
        inv = _inventory(python)
        entry = python.parent / ("vllm.exe" if os.name == "nt" else "vllm")
        if not entry.is_file():
            raise ValueError("vLLM executable is unavailable")
        h.update(inv["fingerprint"].encode())
        h.update(entry.read_bytes())
        return h.hexdigest()
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            h.update(encode([relative, "link", os.readlink(path)]).encode())
        elif path.is_file():
            h.update(encode([relative, path.stat().st_size]).encode())
            with path.open("rb") as f:
                while chunk := f.read(1024 * 1024):
                    h.update(chunk)
    return h.hexdigest()


def _managed_path(store, item):
    engine, tag, target = item.get("engine"), item.get("tag"), item.get("target")
    if engine not in PROJECTS or not isinstance(tag, str) or not TAG.fullmatch(tag):
        raise ValueError("Invalid engine installation identity")
    if target not in {x["id"] for x in targets(engine)[0]}:
        raise ValueError("Invalid engine target")
    root = store.root / "engines"
    expected = root / ("llama-cpp" if engine == "llama.cpp" else "vllm") / tag / target
    if Path(item.get("directory", "")) != expected:
        raise ValueError("Engine path does not match its managed identity")
    for component in (
        root,
        root / expected.relative_to(root).parts[0],
        expected.parent,
        expected,
    ):
        if component.is_symlink():
            raise ValueError("Engine directory contains a symbolic link")
    if not expected.resolve().is_relative_to(store.root.resolve()):
        raise ValueError("Engine directory is outside the workspace")
    return expected


def _safe_environment(root):
    env = {
        **_platform_environment(),
        "PATH": os.environ.get("PATH", ""),
        "HOME": str(root / "home"),
        "HF_HOME": str(root / "cache" / "hub"),
        "XDG_CACHE_HOME": str(root / "cache"),
        "XDG_CONFIG_HOME": str(root / "config"),
        "UV_CACHE_DIR": str(root / "cache" / "uv"),
        "UV_NO_CONFIG": "1",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": str(root / "home" / ".gitconfig"),
        "GIT_TERMINAL_PROMPT": "0",
        "PYTHONNOUSERSITE": "1",
        "HF_HUB_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "PYTHONUTF8": "1",
    }
    if os.name == "nt":
        env.update(
            USERPROFILE=env["HOME"],
            LOCALAPPDATA=env["XDG_CACHE_HOME"],
            APPDATA=env["XDG_CACHE_HOME"],
        )
    for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES"):
        if name in os.environ:
            env[name] = os.environ[name]
    return env


def _run(args, root, log, timeout=120):
    result = subprocess.run(
        args,
        cwd=root,
        env=_safe_environment(root),
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    log.append((result.stdout + result.stderr)[-30000:])
    if result.returncode:
        raise ValueError(
            f"Engine setup command failed: {(result.stderr or result.stdout)[-1800:]}"
        )
    return result.stdout + result.stderr


def _llama_version(output, tag):
    """Match either upstream version format, ignoring hashes and compiler versions."""
    line = next(
        (
            s.strip()
            for s in output.splitlines()
            if s.strip().lower().startswith("version")
        ),
        "",
    )
    if re.fullmatch(r"b\d+", tag):
        match = re.search(r"\bbuild\s+(\d+)\b", line, re.I) or re.match(
            r"version:?\s+b?(\d+)(?:\s|$)", line, re.I
        )
        verified = match and match[1] == tag[1:]
    else:
        verified = tag in line.replace(":", " ").split()
    if not verified:
        raise ValueError("llama-server reported a different release version")
    return line[:160]


def execute(store, action, payload, job_id):
    if action not in ("engine_install", "engine_pin_release"):
        raise ValueError("Unknown engine installation job")
    plan = payload["plan"]
    if payload.get("digest") != hashlib.sha256(encode(plan).encode()).hexdigest():
        raise ValueError("Engine installation plan changed")
    if (plan["system"], plan["architecture"]) != _host():
        raise ValueError("Installation host changed since review")
    review = preview(store, plan["engine"], plan["tag"], plan["target"])
    if review != payload:
        raise ValueError("Release or host changed after review; preview again")
    if action == "engine_pin_release":
        if not plan.get("needs_checksums"):
            raise ValueError("This release does not require a local checksum")
        # Nothing is retained or executed from the first download. A second
        # operator review covers the actual hashes used by the install job.
        pins = [
            dict(source=asset, sha256=_download(asset))
            for asset in plan["assets"]
            if asset["sha256"] is None
        ]
        for pin in pins:
            store.put("engine_asset_pin", {**pin, "job_id": job_id})
        return {"pins": pins}
    if not plan["supported"] or not plan["assets"]:
        raise ValueError(plan["reason"] or "No verified files to install")
    destination = _managed_path(store, plan)
    if destination.exists():
        raise ValueError("Engine destination is unavailable")
    destination.parent.mkdir(parents=True, exist_ok=True)
    _managed_path(store, plan)
    uid = uuid.uuid4().hex
    item = dict(
        engine=plan["engine"],
        tag=plan["tag"],
        target=plan["target"],
        directory=str(destination),
        status="installing",
        job_id=job_id,
        source_url=plan["source_url"],
        assets=plan["assets"],
        system=plan["system"],
        architecture=plan["architecture"],
    )
    store.put("engine_installation", item, uid)
    logs = []
    try:
        with tempfile.TemporaryDirectory(
            prefix=".install-", dir=destination.parent
        ) as temp:
            work = Path(temp)
            item["staging"] = str(work)
            store.put("engine_installation", item, uid)
            (work / "home").mkdir()
            downloads = work / "downloads"
            downloads.mkdir()
            for asset in plan["assets"]:
                _download(asset, downloads / asset["name"])
            output = work / "install" if plan["engine"] == "llama.cpp" else destination
            output.mkdir()
            if plan["engine"] == "llama.cpp":
                archive = downloads / plan["assets"][0]["name"]
                if archive.name.endswith(".zip"):
                    _safe_zip(archive, output)
                else:
                    _safe_tar(archive, output)
                executable_name = (
                    "llama-server.exe"
                    if plan["system"] == "Windows"
                    else "llama-server"
                )
                found = list(output.rglob(executable_name))
                if len(found) != 1 or not found[0].is_file():
                    raise ValueError(
                        "Selected release does not contain exactly one llama-server"
                    )
                executable = found[0]
                executable.chmod(executable.stat().st_mode | 0o111)
                if len(plan["assets"]) > 1:
                    runtime = work / "runtime"
                    runtime.mkdir()
                    archive = downloads / plan["assets"][1]["name"]
                    if archive.name.endswith(".zip"):
                        _safe_zip(archive, runtime)
                    else:
                        _safe_tar(archive, runtime)
                    libraries = [
                        file
                        for file in runtime.rglob("*")
                        if file.is_file() and not file.is_symlink()
                    ]
                    if not libraries:
                        raise ValueError("CUDA runtime archive contains no libraries")
                    for library in libraries:
                        target = executable.parent / library.name
                        if target.exists():
                            raise ValueError(
                                "CUDA runtime archive conflicts with the engine"
                            )
                        shutil.copy2(library, target)
                version = _llama_version(
                    _run([str(executable), "--version"], work, logs), plan["tag"]
                )
            else:
                uv = shutil.which("uv")
                if not uv:
                    raise ValueError("Install uv and add it to PATH")
                _run(
                    [
                        uv,
                        "venv",
                        "--no-project",
                        "--python",
                        sys.executable,
                        str(output / "env"),
                    ],
                    work,
                    logs,
                    120,
                )
                python = output / "env" / VENV_PYTHON
                _run(
                    [
                        uv,
                        "pip",
                        "install",
                        "--python",
                        str(python),
                        *[str(downloads / asset["name"]) for asset in plan["assets"]],
                    ],
                    work,
                    logs,
                    3600,
                )
                if plan["target"] == "metal":
                    from .engine_metal import torch_requirements

                    requirements = torch_requirements(
                        downloads / plan["assets"][1]["name"]
                    )
                    if requirements:
                        requirements_file = work / "requirements-torch.txt"
                        requirements_file.write_text(requirements, encoding="utf-8")
                        _run(
                            [
                                uv,
                                "pip",
                                "install",
                                "--python",
                                str(python),
                                "--no-deps",
                                "-r",
                                str(requirements_file),
                            ],
                            work,
                            logs,
                            3600,
                        )
                executable = python.parent / (
                    "vllm.exe" if plan["system"] == "Windows" else "vllm"
                )
                if not executable.is_file():
                    raise ValueError("vLLM did not install its command")
                version = _run([str(executable), "--version"], work, logs, 120)
                if plan["tag"].removeprefix("v") not in version:
                    raise ValueError("vLLM reported a different release version")
                inventory = _inventory(python)
                version = inventory["versions"].get("vllm", "")
                expected = plan["tag"].removeprefix("v")
                if version.split("+")[0] != expected:
                    raise ValueError(
                        "Installed vLLM distribution does not match the selected release"
                    )
                if (
                    plan["target"] == "metal"
                    and inventory["versions"].get("vllm-metal", "").split("+")[0]
                    != expected
                ):
                    raise ValueError(
                        "Installed vLLM-Metal plugin does not match the selected release"
                    )
            if plan["engine"] == "llama.cpp":
                rel = executable.relative_to(output)
                output.rename(destination)
                executable = destination / rel
            item.update(
                status="verified",
                executable=str(executable),
                version=version,
                log="\n".join(logs)[-30000:],
                fingerprint=_fingerprint(destination, plan["engine"]),
            )
            return store.put("engine_installation", item, uid)
    except Exception as exc:
        item.update(status="failed", log=("\n".join(logs) + "\n" + str(exc))[-30000:])
        store.put("engine_installation", item, uid)
        raise


def reconcile(store):
    """Mark interrupted installs failed after the owner's job reconciliation."""
    for item in store.list("engine_installation"):
        if item.get("status") != "installing":
            continue
        try:
            job = store.job(item["job_id"])
        except (KeyError, ValueError):
            job = None
        if job and job["status"] == "running":
            continue
        try:
            destination = _managed_path(store, item)
            staging = Path(item.get("staging", ""))
            if (
                staging.parent == destination.parent
                and staging.name.startswith(".install-")
                and not staging.is_symlink()
                and staging.is_dir()
            ):
                shutil.rmtree(staging)
        except (OSError, ValueError):
            # Preserve the path for explicit inspection if cleanup is unsafe.
            pass
        reason = "Installation was interrupted. Inspect retained files and retry."
        store.put(
            "engine_installation",
            {
                **item,
                "status": "failed",
                "log": (item.get("log", "") + "\n" + reason)[-30000:],
            },
            item["id"],
        )


def verified_installation(store, installation_id):
    item = store.get(installation_id, "engine_installation")
    if item.get("status") != "verified":
        raise ValueError("Engine installation is not verified")
    if (item.get("system"), item.get("architecture")) != _host():
        raise ValueError("Engine installation belongs to another host")
    root = _managed_path(store, item)
    if not root.is_dir():
        raise ValueError("Engine installation is unavailable")
    executable = Path(item["executable"])
    if (
        not executable.is_relative_to(root)
        or not executable.resolve().is_relative_to(root.resolve())
        or not executable.is_file()
    ):
        raise ValueError("Engine executable is unavailable")
    if _fingerprint(root, item["engine"]) != item["fingerprint"]:
        raise ValueError("Engine installation changed since verification")
    return item


def remove_installation(store, installation_id):
    item = store.get(installation_id, "engine_installation")
    root = _managed_path(store, item)
    if item["status"] == "retired":
        raise ValueError("Engine installation is already retired")
    for other in store.list("engine_installation"):
        if (
            other["id"] != installation_id
            and other.get("status") in ("installing", "verified")
            and other.get("directory") == str(root)
        ):
            raise ValueError("Another installation owns this engine directory")
    if root.exists():
        shutil.rmtree(root)
    return store.put(
        "engine_installation", {**item, "status": "retired"}, installation_id
    )
