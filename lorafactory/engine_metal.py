"""Match vLLM releases to official Apple Silicon Metal wheels.

The Metal project's own release metadata declares the matching vLLM core.
Both archives are selected by the engine installer and verified using GitHub's
published digests before this module reads their packaged requirements.
"""

import re
import sys
from urllib.parse import quote
from zipfile import BadZipFile, ZipFile

import httpx

METAL_PROJECT = "vllm-project/vllm-metal"
CORE_PROJECT = "vllm-project/vllm"
CORE_TAG = re.compile(r"v\d+\.\d+\.\d+(?:[a-zA-Z0-9.]+)?")
TORCH_PIN = re.compile(r"(torch|torchvision|torchaudio)==[0-9][A-Za-z0-9.+_-]*")
TORCH_INDEXES = {
    "https://download.pytorch.org/whl/cpu",
    "https://download.pytorch.org/whl/nightly/cpu",
}


def compatible_core(tag):
    """Read the exact Metal release's compatibility declaration, without executing it."""
    if not CORE_TAG.fullmatch(tag):
        raise ValueError("This vLLM release tag is not supported by Metal")
    url = (
        "https://raw.githubusercontent.com/vllm-project/vllm-metal/"
        + quote(tag, safe="")
        + "/.github/vllm-release-tag.commit"
    )
    result = httpx.get(
        url,
        headers={"User-Agent": "LoRAFactory"},
        timeout=30,
        follow_redirects=False,
    )
    if result.status_code == 404:
        raise ValueError("This Metal release does not declare its compatible vLLM core")
    result.raise_for_status()
    value = result.text.strip()
    if len(value) > 64 or not CORE_TAG.fullmatch(value):
        raise ValueError("Invalid upstream Metal compatibility declaration")
    return value


def resolve(release, tag, get_release, find_asset):
    """Return the exact core wheel followed by its matching Metal release wheel."""
    if not isinstance(tag, str) or not CORE_TAG.fullmatch(tag):
        raise ValueError("This vLLM release tag is not supported by Metal")
    if sys.version_info[:2] not in ((3, 12), (3, 13)):
        raise ValueError("vLLM Metal requires Python 3.12 or Python 3.13")
    version = tag[1:]
    py = f"cp{sys.version_info[0]}{sys.version_info[1]}"
    metal = get_release(METAL_PROJECT, tag)
    if compatible_core(tag) != tag:
        raise ValueError(
            "The Metal release does not support the selected vLLM core version"
        )
    core = find_asset(
        release,
        CORE_PROJECT,
        tag,
        rf"vllm-{re.escape(version)}\+cpu-(?:cp38-abi3|{py}-{py})-macosx_\d+_\d+_arm64\.whl",
    )
    plugin = find_asset(
        metal,
        METAL_PROJECT,
        tag,
        rf"vllm_metal-{re.escape(version)}-{py}-{py}-macosx_\d+_\d+_arm64\.whl",
    )
    return [core, plugin]


def torch_requirements(wheel):
    """Return approved upstream Torch pins, or None for older wheels without them."""
    try:
        with ZipFile(wheel) as archive:
            name = "vllm_metal/requirements-torch.txt"
            try:
                info = archive.getinfo(name)
            except KeyError:
                return None
            if info.file_size > 65536:
                raise ValueError("Metal Torch requirements file is too large")
            contents = archive.read(info).decode("utf-8")
    except (BadZipFile, UnicodeError, OSError) as exc:
        raise ValueError("Cannot read the reviewed Metal wheel") from exc
    entries = []
    seen = set()
    for line in contents.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith(("--index-url ", "--extra-index-url ")):
            _, url = line.split(maxsplit=1)
            if url not in TORCH_INDEXES:
                raise ValueError("Metal Torch requirements use an unreviewed index")
            entries.append(line)
            continue
        match = TORCH_PIN.fullmatch(line)
        if not match or match.group(1) in seen:
            raise ValueError("Metal Torch requirements contain an unsupported entry")
        seen.add(match.group(1))
        entries.append(line)
    if not seen:
        raise ValueError("Metal Torch requirements contain no pinned packages")
    return "\n".join(entries) + "\n"
