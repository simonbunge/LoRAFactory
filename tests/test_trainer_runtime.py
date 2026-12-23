"""Runtime review, selection, and drift checks using isolated test doubles."""

import json
from types import SimpleNamespace

import pytest

from lorafactory import runtimes
from lorafactory.store import Store


def fake_recipe(device):
    return {
        "id": f"unsloth-{device}",
        "name": f"Unsloth {device}",
        "version": "1",
        "role": "trainer",
        "device": device,
        "supported": True,
        "reason": None,
        "packages": ["unsloth==1"],
        "wrapper_hashes": {"wrapper": "hash", "runner": "hash"},
    }


def test_recipe_selection_and_stale_review(tmp_path, monkeypatch):
    monkeypatch.setattr(runtimes, "trainer_recipe", fake_recipe)
    store = Store(tmp_path)
    recipes = store.call("runtime_recipes", {})["items"]
    assert {r["id"] for r in recipes} == {"scorer-v1", "unsloth-mlx", "unsloth-cuda"}
    preview = store.call("runtime_preview", {"id": "unsloth-mlx"})
    assert preview["recipe"]["device"] == "mlx"
    assert not store.jobs()
    with pytest.raises(ValueError, match="Refresh installation preview"):
        store.call("runtime_install", {"id": "unsloth-mlx", "digest": "stale"})


def test_install_reprobe_drift_and_retire(tmp_path, monkeypatch):
    monkeypatch.setattr(runtimes, "trainer_recipe", fake_recipe)
    monkeypatch.setattr(runtimes.shutil, "which", lambda name: "/fake/uv")
    inventory = {"versions": {"unsloth": "1"}, "fingerprint": "a", "python": "3.12"}

    def install(root, recipe, uv, log):
        python = root / "env" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.touch()

    monkeypatch.setattr(runtimes, "_install_trainer", install)
    monkeypatch.setattr(
        runtimes, "_probe_trainer", lambda *_: ({"device": "mlx"}, dict(inventory))
    )
    monkeypatch.setattr(runtimes, "_inventory", lambda _: dict(inventory))
    store = Store(tmp_path)
    review = store.call("runtime_preview", {"id": "unsloth-mlx"})
    item = runtimes.execute(store, "runtime_install", review, "job-id")
    selected = runtimes.trainer_installation(store, item["id"], "mlx")
    assert selected["id"] == item["id"]
    assert selected["fingerprint"] == "a"
    assert selected["python"].endswith("/env/bin/python")
    with pytest.raises(ValueError, match="does not match"):
        runtimes.trainer_installation(store, item["id"], "cuda")
    inventory["fingerprint"] = "changed"
    with pytest.raises(ValueError, match="changed since verification"):
        runtimes.trainer_installation(store, item["id"], "mlx")
    runtimes.execute(store, "runtime_probe", {"id": item["id"]}, "job-id")
    assert (
        runtimes.trainer_installation(store, item["id"], "mlx")["fingerprint"]
        == "changed"
    )
    store.call("runtime_retire", {"id": item["id"]})
    with pytest.raises(ValueError, match="verification"):
        runtimes.trainer_installation(store, item["id"], "mlx")


def test_probe_checks_pins_device_and_isolated_environment(tmp_path, monkeypatch):
    recipe = fake_recipe("mlx")
    python = tmp_path / "env" / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setattr(
        runtimes,
        "_inventory",
        lambda _: {"versions": {"unsloth": "1"}, "fingerprint": "a", "python": "3.12"},
    )
    seen = {}

    def run(args, **kwargs):
        seen.update(args=args, **kwargs)
        return SimpleNamespace(
            returncode=0, stdout="log\n" + json.dumps({"device": "mlx"}), stderr=""
        )

    monkeypatch.setattr(runtimes.subprocess, "run", run)
    monkeypatch.setattr(runtimes, "_training_probe", lambda *_: {"steps": 1})
    probe, _ = runtimes._probe_trainer(tmp_path, recipe, [])
    assert probe["device"] == "mlx"
    assert seen["args"][-1] == "--probe"
    assert seen["env"]["HF_HUB_OFFLINE"] == "1"
    assert seen["env"]["TRANSFORMERS_OFFLINE"] == "1"
    assert seen["env"]["HOME"].startswith(str(tmp_path))
    assert seen["env"]["HF_HOME"].startswith(str(tmp_path))
    recipe["packages"] = ["unsloth==2"]
    with pytest.raises(ValueError, match="Installed package does not match"):
        runtimes._probe_trainer(tmp_path, recipe, [])


def test_inventory_reads_metadata_without_invoking_trainer(tmp_path, monkeypatch):
    import sys

    env = tmp_path / "env"
    python = env / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_bytes(b"not executable")
    (env / "pyvenv.cfg").write_text("home = synthetic")
    site = (
        env
        / "lib"
        / f"python{sys.version_info.major}.{sys.version_info.minor}"
        / "site-packages"
    )
    info = site / "example-1.0.dist-info"
    info.mkdir(parents=True)
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: Example\nVersion: 1.0\n"
    )
    (info / "RECORD").write_text("example.py,,\nexample-1.0.dist-info/METADATA,,\n")
    module = site / "example.py"
    module.write_text('raise RuntimeError("never import during preview")')
    monkeypatch.setattr(
        runtimes.subprocess,
        "run",
        lambda *a, **kw: pytest.fail("invoked an executable"),
    )
    inventory = runtimes._inventory(python)
    assert inventory["versions"] == {"example": "1.0"}
    assert runtimes._inventory(python) == inventory
    module.write_text("# changed")
    assert runtimes._inventory(python)["fingerprint"] != inventory["fingerprint"]
