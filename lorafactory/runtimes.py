"""A reviewed offline recipe for the bundled deterministic scoring connector."""

import hashlib
import inspect
import json
import os
import platform
import shutil
import subprocess
import sys
import time
import uuid

from .benchmark import score_case, score_results
from .store import encode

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


def handle(store, action, p):
    if action == "runtime_recipes":
        return {"items": [recipe()]}
    if action in ("runtime_preview", "runtime_install"):
        r = recipe()
        if p["id"] != r["id"]:
            raise ValueError("Unknown recipe")
        review = {"recipe": r, "digest": hashlib.sha256(encode(r).encode()).hexdigest()}
        if action == "runtime_preview":
            return review
        if p.get("digest") != review["digest"]:
            raise ValueError("Refresh installation preview")
        return store.enqueue(action, review)
    inst = store.get(p["id"], "installation")
    if inst["status"] == "retired":
        raise ValueError("Installation retired")
    if action == "runtime_retire":
        return store.put("installation", {**inst, "status": "retired"}, inst["id"])
    if action == "runtime_score" and inst["status"] != "verified":
        raise ValueError("Verification required")
    return store.enqueue(action, {"id": inst["id"], "inputs": p.get("inputs", {})})


def invoke(root, r, inputs):
    if hashlib.sha256((root / "scorer.py").read_bytes()).hexdigest() != r["sha256"]:
        raise ValueError("Installed scorer changed")
    proc = subprocess.run(
        [root / "env/bin/python", "-I", "scorer.py"],
        cwd=root,
        input=encode(inputs),
        capture_output=True,
        text=True,
        env={},
        timeout=30,
    )
    if proc.returncode:
        raise ValueError(proc.stderr)
    return json.loads(proc.stdout)


def execute(store, action, p, job_id):
    if action == "runtime_install":
        r = p["recipe"]
        if recipe() != r:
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
                env={"PATH": os.environ["PATH"], "UV_CACHE_DIR": str(root / ".cache")},
                capture_output=True,
                text=True,
                timeout=60,
            )
            item["log"].append(result.stdout + result.stderr)
            if result.returncode:
                raise ValueError(result.stderr)
            (root / "scorer.py").write_bytes(source())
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
