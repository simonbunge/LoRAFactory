"""Engine release provenance, installer review and managed-path safety."""

import io
import tarfile
import zipfile
from pathlib import Path

import pytest

from lorafactory import engine_installs as engines
from lorafactory.store import Store


def asset(project, tag, name, digest="a" * 64):
    return {
        "name": name,
        "size": 123,
        "digest": "sha256:" + digest if digest else None,
        "browser_download_url": f"https://github.com/{project}/releases/download/{tag}/{name}",
    }


def release(tag="b123"):
    return {
        "tag_name": tag,
        "name": tag,
        "html_url": f"https://github.com/ggml-org/llama.cpp/releases/tag/{tag}",
        "assets": [
            asset("ggml-org/llama.cpp", tag, f"llama-{tag}-bin-macos-arm64.tar.gz"),
            asset("ggml-org/llama.cpp", tag, f"llama-{tag}-bin-ubuntu-x64.tar.gz"),
            asset(
                "ggml-org/llama.cpp",
                tag,
                f"llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz",
            ),
            asset(
                "ggml-org/llama.cpp",
                tag,
                f"cudart-llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz",
            ),
            asset("ggml-org/llama.cpp", tag, f"llama-{tag}-bin-win-cpu-x64.zip"),
        ],
    }


def test_discovery_and_review_are_pure_and_paginated(tmp_path, monkeypatch):
    s = Store(tmp_path)
    seen = []
    data = release()
    monkeypatch.setattr(engines, "_host", lambda: ("Darwin", "arm64"))

    def get(url):
        seen.append(url)
        return [data] * 100 if "per_page" in url else data

    monkeypatch.setattr(engines, "_get", get)
    listing = engines.releases("llama.cpp", 2)
    assert listing["page"] == 2 and listing["has_more"]
    assert listing["items"][0]["tag"] == "b123"
    assert listing["default_target"] == "metal"
    assert seen[0].endswith("per_page=100&page=2")
    review = engines.preview(s, "llama.cpp", "b123", "metal")
    assert review["plan"]["supported"] and len(review["digest"]) == 64
    assert review["plan"]["assets"][0]["sha256"] == "a" * 64
    assert not s.jobs() and not (s.root / "engines").exists()
    with pytest.raises(ValueError, match="Refresh"):
        engines.handle(
            s,
            "engine_install",
            {
                "engine": "llama.cpp",
                "tag": "b123",
                "target": "metal",
                "digest": "stale",
            },
        )
    assert not s.jobs()
    queued = engines.handle(
        s,
        "engine_install",
        {
            "engine": "llama.cpp",
            "tag": "b123",
            "target": "metal",
            "digest": review["digest"],
        },
    )
    assert queued["action"] == "engine_install" and queued["payload"] == review


def test_cuda_runtime_companion_and_unsupported_target(tmp_path, monkeypatch):
    data = release()
    monkeypatch.setattr(engines, "_get", lambda url: data)
    monkeypatch.setattr(engines, "_host", lambda: ("Linux", "x64"))
    s = Store(tmp_path)
    review = engines.preview(s, "llama.cpp", "b123", "cuda12")
    assert review["plan"]["supported"]
    assert [x["name"] for x in review["plan"]["assets"]] == [
        "llama-b123-bin-ubuntu-cuda-12.8-x64.tar.gz",
        "cudart-llama-b123-bin-ubuntu-cuda-12.8-x64.tar.gz",
    ]
    data["assets"].pop()
    blocked = engines.preview(s, "llama.cpp", "b123", "metal")
    assert not blocked["plan"]["supported"] and "macOS" in blocked["plan"]["reason"]
    with pytest.raises(ValueError, match="exact GitHub"):
        engines.preview(s, "llama.cpp", "../../bad", "cpu")


def test_missing_digest_and_changed_release_fail_closed(tmp_path, monkeypatch):
    data = release()
    data["assets"][0]["digest"] = None
    monkeypatch.setattr(engines, "_get", lambda url: data)
    monkeypatch.setattr(engines, "_host", lambda: ("Darwin", "arm64"))
    s = Store(tmp_path)
    first = engines.preview(s, "llama.cpp", "b123", "metal")
    assert not first["plan"]["supported"] and "digest" in first["plan"]["reason"]
    data["assets"][0]["digest"] = "sha256:" + "a" * 64
    reviewed = engines.preview(s, "llama.cpp", "b123", "metal")
    data["assets"][0]["digest"] = "sha256:" + "b" * 64
    with pytest.raises(ValueError, match="Refresh"):
        engines.handle(
            s,
            "engine_install",
            {
                "engine": "llama.cpp",
                "tag": "b123",
                "target": "metal",
                "digest": reviewed["digest"],
            },
        )


@pytest.mark.parametrize(
    "name", ["../outside", "/absolute", "C:/windows", "dir/../../outside"]
)
def test_zip_rejects_traversal_even_across_host_path_conventions(tmp_path, name):
    archive = tmp_path / "file.zip"
    with zipfile.ZipFile(archive, "w") as f:
        f.writestr(name, "unsafe")
    with pytest.raises(ValueError, match="unsafe"):
        engines._safe_zip(archive, tmp_path / "output")
    assert not (tmp_path / "outside").exists()


def test_tar_rejects_symlink_escape(tmp_path):
    archive = tmp_path / "file.tar"
    with tarfile.open(archive, "w") as f:
        link = tarfile.TarInfo("escape")
        link.type = tarfile.SYMTYPE
        link.linkname = "../outside"
        f.addfile(link)
    with pytest.raises((ValueError, tarfile.TarError)):
        engines._safe_tar(archive, tmp_path / "output")


def test_verification_and_removal_require_owned_unchanged_directory(
    tmp_path, monkeypatch
):
    s = Store(tmp_path / "data")
    monkeypatch.setattr(engines, "_host", lambda: ("Linux", "x64"))
    root = s.root / "engines" / "llama-cpp" / "b123" / "cpu"
    root.mkdir(parents=True)
    executable = root / "llama-server"
    executable.write_bytes(b"real")
    item = s.put(
        "engine_installation",
        dict(
            engine="llama.cpp",
            tag="b123",
            target="cpu",
            directory=str(root),
            executable=str(executable),
            status="verified",
            system="Linux",
            architecture="x64",
            fingerprint=engines._fingerprint(root, "llama.cpp"),
        ),
    )
    assert engines.verified_installation(s, item["id"])["id"] == item["id"]
    stale = s.put("engine_installation", {**item, "status": "failed"}, "stale")
    with pytest.raises(ValueError, match="another|Another"):
        engines.remove_installation(s, stale["id"])
    executable.write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        engines.verified_installation(s, item["id"])
    assert engines.remove_installation(s, item["id"])["status"] == "retired"
    assert not root.exists()


def test_symlinked_parent_and_unrelated_paths_are_rejected(tmp_path, monkeypatch):
    s = Store(tmp_path / "state")
    outside = tmp_path / "external"
    outside.mkdir()
    (outside / "keep").write_text("data")
    try:
        (s.root / "engines").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("Directory symbolic links unavailable")
    monkeypatch.setattr(engines, "_host", lambda: ("Linux", "x64"))
    item = s.put(
        "engine_installation",
        dict(
            engine="llama.cpp",
            tag="b1",
            target="cpu",
            directory=str(s.root / "engines" / "llama-cpp" / "b1" / "cpu"),
            executable=str(outside / "keep"),
            status="verified",
            system="Linux",
            architecture="x64",
            fingerprint="x",
        ),
    )
    with pytest.raises(ValueError, match="symbolic link"):
        engines.verified_installation(s, item["id"])
    with pytest.raises(ValueError, match="symbolic link"):
        engines.remove_installation(s, item["id"])
    assert (outside / "keep").read_text() == "data"


def test_vllm_entry_point_is_part_of_the_fingerprint(tmp_path, monkeypatch):
    root = tmp_path / "app"
    python = root / "env" / engines.VENV_PYTHON
    python.parent.mkdir(parents=True)
    entry = python.parent / ("vllm.exe" if engines.os.name == "nt" else "vllm")
    entry.write_bytes(b"old")
    monkeypatch.setattr(engines, "_inventory", lambda _: {"fingerprint": "deps"})
    original = engines._fingerprint(root, "vllm")
    entry.write_bytes(b"new")
    assert engines._fingerprint(root, "vllm") != original


def test_install_verifies_and_registers_only_exact_release(tmp_path, monkeypatch):
    import hashlib

    data = release()
    monkeypatch.setattr(engines, "_get", lambda _: data)
    monkeypatch.setattr(engines, "_host", lambda: ("Darwin", "arm64"))
    s = Store(tmp_path)
    reviewed = engines.preview(s, "llama.cpp", "b123", "metal")

    def download(asset, destination):
        with tarfile.open(destination, "w:gz") as archive:
            binary = tarfile.TarInfo("llama-b123/llama-server")
            binary.mode = 0o755
            contents = b"fixture binary"
            binary.size = len(contents)
            archive.addfile(binary, io.BytesIO(contents))
        assert asset["sha256"] == "a" * 64

    monkeypatch.setattr(engines, "_download", download)
    monkeypatch.setattr(engines, "_run", lambda *_: "version b123")
    item = engines.execute(s, "engine_install", reviewed, "job-1")
    assert item["status"] == "verified"
    assert item["directory"] == reviewed["plan"]["directory"]
    assert Path(item["executable"]).read_bytes() == b"fixture binary"
    assert engines.verified_installation(s, item["id"]) == item
    assert len(item["fingerprint"]) == hashlib.sha256().digest_size * 2
    assert not list(Path(item["directory"]).parent.glob(".install-*"))
    with pytest.raises(ValueError, match="already installed"):
        engines.handle(
            s,
            "engine_install",
            {
                "engine": "llama.cpp",
                "tag": "b123",
                "target": "metal",
                "digest": reviewed["digest"],
            },
        )


def test_failed_download_keeps_failure_evidence_without_installing(
    tmp_path, monkeypatch
):
    data = release()
    monkeypatch.setattr(engines, "_get", lambda _: data)
    monkeypatch.setattr(engines, "_host", lambda: ("Darwin", "arm64"))
    s = Store(tmp_path)
    reviewed = engines.preview(s, "llama.cpp", "b123", "metal")

    def failed(*_):
        raise ValueError("Digest mismatch")

    monkeypatch.setattr(engines, "_download", failed)
    with pytest.raises(ValueError, match="Digest mismatch"):
        engines.execute(s, "engine_install", reviewed, "job-1")
    (item,) = s.list("engine_installation")
    assert item["status"] == "failed" and "Digest mismatch" in item["log"]
    assert not Path(item["directory"]).exists()
    assert not list(Path(item["directory"]).parent.glob(".install-*"))


def test_cuda_runtime_is_placed_next_to_server_before_probe(tmp_path, monkeypatch):
    data = release()
    monkeypatch.setattr(engines, "_get", lambda _: data)
    monkeypatch.setattr(engines, "_host", lambda: ("Linux", "x64"))
    s = Store(tmp_path)
    review = engines.preview(s, "llama.cpp", "b123", "cuda12")

    def download(asset, destination):
        with tarfile.open(destination, "w:gz") as archive:
            if asset["name"].startswith("cudart"):
                relative = "cudart-llama-b123-bin-ubuntu-cuda-12.8-x64/libcudart.so.12"
            else:
                relative = "llama-b123/llama-server"
            binary = tarfile.TarInfo(relative)
            binary.mode = 0o755
            contents = b"fixture"
            binary.size = len(contents)
            archive.addfile(binary, io.BytesIO(contents))

    def run(args, root, log, timeout=120):
        assert (Path(args[0]).parent / "libcudart.so.12").read_bytes() == b"fixture"
        return "version b123"

    monkeypatch.setattr(engines, "_download", download)
    monkeypatch.setattr(engines, "_run", run)
    item = engines.execute(s, "engine_install", review, "job-1")
    assert (Path(item["executable"]).parent / "libcudart.so.12").is_file()
    assert engines.verified_installation(s, item["id"])["target"] == "cuda12"


def test_reconcile_preserves_active_install_and_marks_interrupted_failed(
    tmp_path, monkeypatch
):
    s = Store(tmp_path)
    monkeypatch.setattr(engines, "_host", lambda: ("Darwin", "arm64"))
    root = s.root / "engines" / "llama-cpp" / "b123" / "metal"
    root.parent.mkdir(parents=True)
    stage = root.parent / ".install-test"
    stage.mkdir()
    (stage / "partial").write_text("temporary")
    root.mkdir()
    (root / "partial").write_text("inspectable")
    job = s.enqueue("engine_install", {"fixture": True})
    with s.db(True) as db:
        db.execute("UPDATE jobs SET status='running' WHERE id=?", (job["id"],))
    item = s.put(
        "engine_installation",
        dict(
            engine="llama.cpp",
            tag="b123",
            target="metal",
            status="installing",
            job_id=job["id"],
            directory=str(root),
            staging=str(stage),
        ),
    )
    engines.reconcile(s)
    assert s.get(item["id"])["status"] == "installing"
    assert stage.exists()
    with s.db(True) as db:
        db.execute("UPDATE jobs SET status='lost' WHERE id=?", (job["id"],))
    engines.reconcile(s)
    assert s.get(item["id"])["status"] == "failed"
    assert "interrupted" in s.get(item["id"])["log"].lower()
    assert not stage.exists()
    assert (root / "partial").read_text() == "inspectable"
    assert engines.remove_installation(s, item["id"])["status"] == "retired"
    assert not root.exists()


def test_github_release_errors_are_usable_api_errors(monkeypatch):
    import httpx

    req = httpx.Request("GET", "https://api.github.com/repos/test/releases")
    for status, message in (
        (403, "rate limit"),
        (429, "rate limit"),
        (404, "could not find"),
        (500, "HTTP 500"),
    ):
        response = httpx.Response(status, request=req)
        monkeypatch.setattr(
            engines.httpx, "get", lambda *a, response=response, **kw: response
        )
        with pytest.raises(ValueError, match=message):
            engines.releases("llama.cpp")
    monkeypatch.setattr(
        engines.httpx,
        "get",
        lambda *a, **kw: (_ for _ in ()).throw(
            httpx.ConnectError("offline", request=req)
        ),
    )
    with pytest.raises(ValueError, match="connectivity"):
        engines.releases("llama.cpp")


def test_intel_macos_uses_the_explicit_cpu_asset(tmp_path, monkeypatch):
    tag = "b123"
    data = release(tag)
    data["assets"].append(
        asset("ggml-org/llama.cpp", tag, f"llama-{tag}-bin-macos-x64.tar.gz")
    )
    monkeypatch.setattr(engines, "_host", lambda: ("Darwin", "x64"))
    monkeypatch.setattr(engines, "_get", lambda _: data)
    entries, default = engines.targets("llama.cpp")
    assert default == "cpu"
    assert next(x for x in entries if x["id"] == "cpu")["supported"]
    assert not next(x for x in entries if x["id"] == "metal")["supported"]
    reviewed = engines.preview(Store(tmp_path), "llama.cpp", tag, "cpu")["plan"]
    assert reviewed["supported"]
    assert reviewed["assets"][0]["name"] == "llama-b123-bin-macos-x64.tar.gz"


def test_github_percent_encoded_wheel_urls_are_verified():
    item = {
        "name": "vllm-0.35.0+cpu-cp38-abi3-macosx_11_0_arm64.whl",
        "size": 123,
        "digest": "sha256:" + "a" * 64,
        "browser_download_url": "https://github.com/vllm-project/vllm/releases/download/v0.35.0/vllm-0.35.0%2Bcpu-cp38-abi3-macosx_11_0_arm64.whl",
    }
    assert engines._asset(item, "vllm-project/vllm", "v0.35.0")["name"] == item["name"]
    item["browser_download_url"] = item["browser_download_url"].replace(
        "github.com", "untrusted.example"
    )
    with pytest.raises(ValueError, match="trusted"):
        engines._asset(item, "vllm-project/vllm", "v0.35.0")


def test_install_environment_is_private_and_keeps_gpu_assignment(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "/private/packages")
    monkeypatch.setenv("UV_INDEX_URL", "https://private.invalid")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    env = engines._safe_environment(tmp_path)
    assert env["HOME"] == str(tmp_path / "home")
    assert env["UV_CACHE_DIR"] == str(tmp_path / "cache" / "uv")
    assert env["UV_NO_CONFIG"] == "1"
    assert env["GIT_CONFIG_NOSYSTEM"] == "1"
    assert env["GIT_TERMINAL_PROMPT"] == "0"
    assert env["CUDA_VISIBLE_DEVICES"] == ""
    assert "PYTHONPATH" not in env and "UV_INDEX_URL" not in env


def test_legacy_release_requires_explicit_checksum_then_new_review(
    tmp_path, monkeypatch
):
    import hashlib
    from contextlib import contextmanager

    store = Store(tmp_path)
    params = dict(engine="llama.cpp", tag="b123", target="metal")
    data = release()
    data["assets"][0].update(digest=None, id=41, size=4, updated_at="first")
    monkeypatch.setattr(engines, "_get", lambda _: data)
    monkeypatch.setattr(engines, "_host", lambda: ("Darwin", "arm64"))
    contents = [b"original"[:4]]
    calls = []

    @contextmanager
    def stream(method, url, **kwargs):
        calls.append(url)
        yield engines.httpx.Response(
            200, content=contents[0], request=engines.httpx.Request(method, url)
        )

    monkeypatch.setattr(engines.httpx, "stream", stream)
    plan = store.command("engine_install_preview", params)
    assert plan["plan"]["needs_checksums"] and not plan["plan"]["supported"]
    assert not calls and not store.jobs() and not (store.root / "engines").exists()
    with pytest.raises(ValueError, match="digest"):
        store.command("engine_install", {**params, "digest": plan["digest"]})
    with pytest.raises(PermissionError):
        store.command(
            "engine_pin_release",
            {**params, "digest": plan["digest"]},
            "mcp",
            ["read", "run"],
        )
    job = store.command("engine_pin_release", {**params, "digest": plan["digest"]})
    result = engines.execute(store, job["action"], job["payload"], job["id"])
    assert len(calls) == 1 and not (store.root / "engines").exists()
    assert result["pins"][0]["sha256"] == hashlib.sha256(contents[0]).hexdigest()
    reviewed = store.command("engine_install_preview", params)
    assert reviewed["plan"]["supported"]
    item = reviewed["plan"]["assets"][0]
    assert (
        item["checksum_source"] == "local"
        and item["sha256"] == result["pins"][0]["sha256"]
    )
    with pytest.raises(ValueError, match="Refresh"):
        store.command("engine_install", {**params, "digest": plan["digest"]})
    contents[0] = b"new!"
    with pytest.raises(ValueError, match="SHA-256"):
        engines.execute(store, "engine_install", reviewed, "job2")
    assert (
        len(calls) == 2 and store.list("engine_installation")[0]["status"] == "failed"
    )
    data["assets"][0]["id"] = 42
    changed = store.command("engine_install_preview", params)
    assert not changed["plan"]["supported"] and changed["plan"]["needs_checksums"]


def test_legacy_windows_cuda_and_linux_wheel_assets(monkeypatch):
    project = "ggml-org/llama.cpp"
    names = [
        "llama-b123-bin-win-cuda-cu12.4-x64.zip",
        "cudart-llama-bin-win-cu12.4-x64.zip",
    ]
    data = {"assets": [asset(project, "b123", name) for name in names]}
    matched = engines._llama_assets(data, "b123", "cuda12", "Windows", "x64")
    assert [file["name"] for file in matched] == names
    monkeypatch.setattr(engines, "_host", lambda: ("Linux", "x64"))
    name = "vllm-0.7.3-cp38-abi3-manylinux1_x86_64.whl"
    data = {"assets": [asset("vllm-project/vllm", "v0.7.3", name)]}
    assert engines._vllm_assets(data, "v0.7.3", "cuda", "x64")[0]["name"] == name


def test_llama_version_recognises_exact_build_only():
    recent = "version: 1.2.0-dev (build 13678, commit 8fc662071)"
    older = "version: 5046 (74d4f5b0)"
    assert engines._llama_version(recent, "b13678") == recent
    assert engines._llama_version(older, "b5046") == older
    for output, tag in (
        (recent, "b1367"),
        (older, "b504"),
        (recent, "b662071"),
        (older + "\nclang 21.0", "b21"),
    ):
        with pytest.raises(ValueError, match="different release"):
            engines._llama_version(output, tag)
