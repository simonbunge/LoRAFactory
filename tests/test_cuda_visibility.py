"""CUDA visibility is passed to jobs and bound to reviewed installations."""

import json
import os
import subprocess

import pytest

from lorafactory import runtimes
from lorafactory.runner import run_once
from lorafactory.store import Store


@pytest.mark.parametrize("visibility", [None, "", "1", "GPU-example-private-uuid"])
def test_visibility_is_preserved_in_job_and_isolated_trainer(
    tmp_path, monkeypatch, visibility
):
    if visibility is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visibility)
    monkeypatch.setenv("A_SECRET_THAT_MUST_NOT_PROPAGATE", "private")
    env = runtimes._environment(tmp_path)
    assert env.get("CUDA_VISIBLE_DEVICES") == visibility
    assert ("CUDA_VISIBLE_DEVICES" in env) == (visibility is not None)
    assert "A_SECRET_THAT_MUST_NOT_PROPAGATE" not in env

    captured = {}
    original = subprocess.Popen

    def capture(*args, **kwargs):
        if kwargs.get("start_new_session") or kwargs.get("creationflags"):
            captured.update(kwargs["env"])
        return original(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", capture)
    store = Store(tmp_path / "state")
    job = store.call("worker_probe", {"worker_id": "local"})
    result = run_once(store)
    assert result["id"] == job["id"] and result["status"] == "succeeded"
    assert captured.get("CUDA_VISIBLE_DEVICES") == visibility
    assert ("CUDA_VISIBLE_DEVICES" in captured) == (visibility is not None)
    assert "A_SECRET_THAT_MUST_NOT_PROPAGATE" not in captured


def test_probe_binds_visibility_without_recording_device_identifier(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-example-private-uuid")
    python = tmp_path / "env" / runtimes.VENV_PYTHON
    python.parent.mkdir(parents=True)
    python.touch()
    recipe = {
        "device": "cuda",
        "packages": ["unsloth==1"],
        "wrapper_hashes": {"x": "x"},
    }
    inventory = {"versions": {"unsloth": "1"}}
    monkeypatch.setattr(runtimes, "_inventory", lambda _: inventory)
    seen = {}

    def invoke(*args, **kwargs):
        seen.update(kwargs["env"])
        return json.dumps({"device": "cuda", "name": "NVIDIA test double"})

    monkeypatch.setattr(runtimes, "_run_checked", invoke)
    monkeypatch.setattr(runtimes, "_training_probe", lambda *args: {"steps": 1})
    result, _ = runtimes._probe_trainer(tmp_path, recipe, [])
    assert seen["CUDA_VISIBLE_DEVICES"] == "GPU-example-private-uuid"
    assert result["cuda_visible_devices_digest"] == runtimes._cuda_visibility_digest(
        os.environ
    )
    assert "GPU-example-private-uuid" not in json.dumps(result)


def test_changed_and_unverified_masks_rejected_for_frozen_runtime(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-private")
    recipe = {"id": "unsloth-cuda", "supported": True, "wrapper_hashes": {"x": "x"}}
    monkeypatch.setattr(runtimes, "trainer_recipe", lambda _: recipe)
    inventory = {"versions": {"unsloth": "1"}, "fingerprint": "version-one"}
    monkeypatch.setattr(runtimes, "_inventory", lambda _: inventory)
    store = Store(tmp_path)
    item = store.put(
        "installation",
        {
            "role": "trainer",
            "status": "verified",
            "recipe": recipe,
            "inventory": inventory,
            "probes": [
                {
                    "result": {
                        "device": "cuda",
                        "name": "test",
                        "cuda_visible_devices_digest": runtimes._cuda_visibility_digest(
                            os.environ
                        ),
                    }
                }
            ],
        },
    )
    python = tmp_path / "installations" / item["id"] / "env" / runtimes.VENV_PYTHON
    python.parent.mkdir(parents=True)
    python.touch()
    selected = runtimes.trainer_installation(store, item["id"], "cuda")
    assert selected["probe"][
        "cuda_visible_devices_digest"
    ] == runtimes._cuda_visibility_digest(os.environ)
    assert "GPU-private" not in json.dumps(selected)

    for changed in ("", "0", "GPU-other"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", changed)
        with pytest.raises(ValueError, match="CUDA device visibility changed"):
            runtimes.trainer_installation(store, item["id"], "cuda")
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    with pytest.raises(ValueError, match="CUDA device visibility changed"):
        runtimes.trainer_installation(store, item["id"], "cuda")
    del item["probes"][-1]["result"]["cuda_visible_devices_digest"]
    store.put("installation", item, item["id"])
    with pytest.raises(
        ValueError, match="CUDA device visibility has not been verified"
    ):
        runtimes.trainer_installation(store, item["id"], "cuda")


def test_unset_and_empty_visibility_have_different_digests():
    assert runtimes._cuda_visibility_digest({}) != runtimes._cuda_visibility_digest(
        {"CUDA_VISIBLE_DEVICES": ""}
    )


def test_visibility_change_during_probe_is_rejected(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    python = tmp_path / "env" / runtimes.VENV_PYTHON
    python.parent.mkdir(parents=True)
    python.touch()
    recipe = {
        "device": "cuda",
        "packages": ["unsloth==1"],
        "wrapper_hashes": {"x": "x"},
    }
    monkeypatch.setattr(
        runtimes, "_inventory", lambda _: {"versions": {"unsloth": "1"}}
    )
    monkeypatch.setattr(
        runtimes, "_run_checked", lambda *args, **kwargs: json.dumps({"device": "cuda"})
    )

    def training(*args):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
        return {"steps": 1}

    monkeypatch.setattr(runtimes, "_training_probe", training)
    with pytest.raises(ValueError, match="visibility changed during verification"):
        runtimes._probe_trainer(tmp_path, recipe, [])
