"""Server and worker distribution contracts."""

import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def project(path):
    return tomllib.loads(path.read_text(encoding="utf-8"))["project"]


def test_server_and_worker_have_matching_versions_and_distinct_commands():
    server = project(ROOT / "pyproject.toml")
    worker = project(ROOT / "packaging" / "worker" / "pyproject.toml")
    assert server["version"] == worker["version"]
    assert set(server["scripts"]) == {"lorafactory", "lorafactory-mcp"}
    assert set(worker["scripts"]) == {"lorafactory-worker"}
    assert set(server["optional-dependencies"]["ml"]) == set(
        worker["optional-dependencies"]["ml"]
    )


def test_worker_distribution_does_not_depend_on_the_server_stack():
    worker = project(ROOT / "packaging" / "worker" / "pyproject.toml")
    required = [dependency.lower() for dependency in worker["dependencies"]]
    assert not any(
        dependency.startswith(("fastapi", "uvicorn", "mcp", "apscheduler"))
        for dependency in required
    )
    assert {"httpx", "psutil"} <= set(required)
