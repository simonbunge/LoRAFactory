"""Review exact upstream vLLM-Metal compatibility without using a GPU."""

import re
from types import SimpleNamespace
from zipfile import ZipFile

import httpx
import pytest

from lorafactory import engine_metal


def test_metal_selects_only_the_matching_core_and_plugin(monkeypatch):
    monkeypatch.setattr(engine_metal, "sys", SimpleNamespace(version_info=(3, 12)))
    monkeypatch.setattr(engine_metal, "compatible_core", lambda _: "v0.35.0")
    core = {
        "assets": [
            {"name": "vllm-0.34.0+cpu-cp38-abi3-macosx_11_0_arm64.whl"},
            {"name": "vllm-0.35.0+cpu-cp38-abi3-macosx_11_0_arm64.whl"},
        ]
    }
    plugin = {
        "assets": [
            {"name": "vllm_metal-0.35.0-cp313-cp313-macosx_15_0_arm64.whl"},
            {"name": "vllm_metal-0.35.0-cp312-cp312-macosx_15_0_arm64.whl"},
        ]
    }
    requested = []

    def release(project, tag):
        requested.append((project, tag))
        return plugin

    def find(data, project, tag, pattern):
        items = [x for x in data["assets"] if re.fullmatch(pattern, x["name"])]
        assert len(items) == 1
        return {**items[0], "project": project, "tag": tag}

    selected = engine_metal.resolve(core, "v0.35.0", release, find)
    assert requested == [("vllm-project/vllm-metal", "v0.35.0")]
    assert selected[0]["name"] == "vllm-0.35.0+cpu-cp38-abi3-macosx_11_0_arm64.whl"
    assert selected[1]["name"] == "vllm_metal-0.35.0-cp312-cp312-macosx_15_0_arm64.whl"
    assert selected[0]["project"] == "vllm-project/vllm"
    assert all(x["tag"] == "v0.35.0" for x in selected)


def test_older_release_python_specific_core_wheel(monkeypatch):
    monkeypatch.setattr(engine_metal, "sys", SimpleNamespace(version_info=(3, 12)))
    monkeypatch.setattr(engine_metal, "compatible_core", lambda _: "v0.30.0")
    names = [
        "vllm-0.30.0+cpu-cp312-cp312-macosx_11_0_arm64.whl",
        "vllm_metal-0.30.0-cp312-cp312-macosx_15_0_arm64.whl",
    ]

    def find(_release, _project, _tag, pattern):
        return next(name for name in names if re.fullmatch(pattern, name))

    assert engine_metal.resolve({}, "v0.30.0", lambda *_: {}, find) == names


def test_mismatched_core_and_unsupported_python_are_rejected(monkeypatch):
    monkeypatch.setattr(engine_metal, "sys", SimpleNamespace(version_info=(3, 12)))
    monkeypatch.setattr(engine_metal, "compatible_core", lambda _: "v0.34.0")
    with pytest.raises(ValueError, match="does not support"):
        engine_metal.resolve({}, "v0.35.0", lambda *_: {}, lambda *_: None)
    monkeypatch.setattr(engine_metal, "sys", SimpleNamespace(version_info=(3, 11)))
    with pytest.raises(ValueError, match="Python 3.12 or Python 3.13"):
        engine_metal.resolve({}, "v0.35.0", lambda *_: {}, lambda *_: None)
    with pytest.raises(ValueError, match="release tag"):
        engine_metal.resolve({}, "../../unsafe", lambda *_: {}, lambda *_: None)


def test_compatibility_reads_only_the_selected_official_tag(monkeypatch):
    seen = []

    def get(url, **options):
        seen.append((url, options))
        return httpx.Response(200, text="v0.35.0\n", request=httpx.Request("GET", url))

    monkeypatch.setattr(engine_metal.httpx, "get", get)
    assert engine_metal.compatible_core("v0.35.0") == "v0.35.0"
    assert seen[0][0] == (
        "https://raw.githubusercontent.com/vllm-project/vllm-metal/"
        "v0.35.0/.github/vllm-release-tag.commit"
    )
    assert seen[0][1]["follow_redirects"] is False


def test_compatibility_rejects_missing_and_malformed_metadata(monkeypatch):
    def response(status, text):
        return httpx.Response(
            status,
            text=text,
            request=httpx.Request("GET", "https://raw.githubusercontent.com/"),
        )

    monkeypatch.setattr(
        engine_metal.httpx, "get", lambda *_a, **_kw: response(404, "Not found")
    )
    with pytest.raises(ValueError, match="does not declare"):
        engine_metal.compatible_core("v0.35.0")
    monkeypatch.setattr(
        engine_metal.httpx,
        "get",
        lambda *_a, **_kw: response(200, "v0.35.0\nunexpected"),
    )
    with pytest.raises(ValueError, match="Invalid upstream"):
        engine_metal.compatible_core("v0.35.0")


def test_requirements_only_allow_pinned_official_torch_packages(tmp_path):
    wheel = tmp_path / "metal.whl"

    def archive(contents):
        with ZipFile(wheel, "w") as out:
            out.writestr("vllm_metal/requirements-torch.txt", contents)

    archive(
        "# packaged requirements\n"
        "--extra-index-url https://download.pytorch.org/whl/nightly/cpu\n"
        "torch==2.16.0.dev20261130\n"
        "torchvision==0.30.0.dev20261130\n"
        "torchaudio==2.11.0.dev20261130\n"
    )
    pins = engine_metal.torch_requirements(wheel)
    assert "torch==2.16.0.dev20261130" in pins
    assert "https://download.pytorch.org/whl/nightly/cpu" in pins
    for invalid in (
        "--extra-index-url https://example.com/simple\ntorch==2.0\n",
        "torch>=2.0\n",
        "torch==2.0\ntorch==3.0\n",
        "-r /tmp/other\ntorch==2.0\n",
        "other==1.0\n",
    ):
        archive(invalid)
        with pytest.raises(ValueError):
            engine_metal.torch_requirements(wheel)
    with ZipFile(wheel, "w") as out:
        out.writestr("METADATA", "legacy wheel")
    assert engine_metal.torch_requirements(wheel) is None
