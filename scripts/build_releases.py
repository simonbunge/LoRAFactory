"""Build and inspect separate server and worker wheels from this checkout."""

import argparse
import configparser
import hashlib
import json
import subprocess
import tomllib
import zipfile
from email import message_from_bytes
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def project(path):
    return tomllib.loads(path.read_text(encoding="utf-8"))["project"]


def inspect_wheel(path, kind, version):
    with zipfile.ZipFile(path) as wheel:
        names = wheel.namelist()
        metadata = next(n for n in names if n.endswith(".dist-info/METADATA"))
        entries = next(n for n in names if n.endswith(".dist-info/entry_points.txt"))
        info = message_from_bytes(wheel.read(metadata))
        sections = configparser.ConfigParser()
        sections.read_string(wheel.read(entries).decode())
        commands = dict(sections["console_scripts"])
        expected = (
            {"lorafactory", "lorafactory-mcp"}
            if kind == "server"
            else {"lorafactory-worker"}
        )
        expected_name = "lorafactory" if kind == "server" else "lorafactory-worker"
        if (
            set(commands) != expected
            or info["Version"] != version
            or info["Name"] != expected_name
        ):
            raise ValueError(f"Unexpected {kind} package metadata")
        if kind == "server":
            if "lorafactory/static/index.html" not in names:
                raise ValueError("Server browser assets are missing")
        else:
            if any(n.startswith("lorafactory/static/") for n in names):
                raise ValueError("Worker package contains server browser assets")
            if "lorafactory/workers.py" not in names:
                raise ValueError("Worker entry point is missing")
            dependencies = [v.lower() for v in info.get_all("Requires-Dist", [])]
            if any(
                v.startswith(("fastapi", "mcp", "uvicorn", "apscheduler"))
                for v in dependencies
            ):
                raise ValueError("Worker package has a server-only dependency")
            for file in (ROOT / "lorafactory").rglob("*.py"):
                packaged = (
                    "lorafactory/" + file.relative_to(ROOT / "lorafactory").as_posix()
                )
                if packaged not in names or wheel.read(packaged) != file.read_bytes():
                    raise ValueError(f"Worker source is missing or stale: {packaged}")
    return {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def build(output, offline=False):
    server = project(ROOT / "pyproject.toml")
    client = project(ROOT / "packaging/worker/pyproject.toml")
    if server["version"] != client["version"]:
        raise ValueError("Server and worker versions must match")
    version = server["version"]
    result = {}
    for kind, source, name in (
        ("server", ROOT, f"lorafactory-{version}-py3-none-any.whl"),
        (
            "worker",
            ROOT / "packaging/worker",
            f"lorafactory_worker-{version}-py3-none-any.whl",
        ),
    ):
        directory = output / kind
        directory.mkdir(parents=True, exist_ok=True)
        args = ["uv", "build", "--wheel", "--out-dir", str(directory)]
        if offline:
            args.append("--offline")
        subprocess.run([*args, str(source)], cwd=ROOT, check=True)
        result[kind] = inspect_wheel(directory / name, kind, version)
    (output / "SHA256SUMS").write_text(
        "".join(
            f"{value['sha256']}  {kind}/{value['file']}\n"
            for kind, value in result.items()
        ),
        encoding="utf-8",
    )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "dist" / "releases")
    parser.add_argument("--offline", action="store_true")
    options = parser.parse_args()
    print(json.dumps(build(options.out_dir.resolve(), options.offline), indent=2))
