"""Service contract checks with synthetic headers and an explicit runtime double."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from safetensors.numpy import save_file

from lorafactory import presets, runtimes, unsloth_jobs
from lorafactory.catalog import Catalog
from lorafactory.main import create_app
from lorafactory.store import Store


@pytest.fixture
def setup(tmp_path, monkeypatch):
    s = Store(tmp_path)
    catalog = Catalog(s)
    base = s.imports / "tiny"
    base.mkdir()
    (base / "config.json").write_text(
        '{"model_type":"llama","max_position_embeddings":128}'
    )
    (base / "tokenizer.json").write_text("{}")
    weights = {
        f"model.layers.0.self_attn.{k}_proj.weight": np.ones((64, 64), dtype="float16")
        for k in ("q", "v")
    }
    save_file(weights, base / "model.safetensors")
    target = catalog.import_local(str(base), "model")
    data = s.put(
        "prepared_data",
        dict(
            train=[{"hash": "a", "prompt": "hello", "completion": "world"}],
            validation=[{"hash": "b", "prompt": "one", "completion": "two"}],
            digest="prepared",
        ),
    )
    mix = s.call("mix_create", {"items": [{"data_id": data["id"]}], "draws": 2})["mix"]
    params = {
        "target_ids": [target["id"]],
        "mix_id": mix["id"],
        "preset": {"device": "mlx", "max_length": 64, "steps": 2, "save_steps": 1},
    }
    monkeypatch.setattr(presets, "version", lambda name: "test")
    return s, params


def test_default_is_unsloth_and_missing_installation_never_falls_back(setup):
    s, params = setup
    plan = s.call("factory_preview", params)["plan"]
    assert plan["preset"]["trainer"] == "unsloth"
    assert plan["preset"]["target_modules"] == ["q_proj", "v_proj"]
    assert not plan["rows"][0]["eligible"]
    assert "installation" in plan["rows"][0]["reasons"][0]
    with pytest.raises(ValueError, match="eligible"):
        s.call("factory_launch", dict(params, expected_digest=plan["digest"]))
    assert not s.jobs() and not s.list("installation")
    assert not (s.root / "training").exists()


def test_reviewed_runtime_native_options_and_changed_environment(setup, monkeypatch):
    s, params = setup
    params["preset"].update(
        installation_id="trainer", quantization="4bit", selection="best_validation"
    )
    runtime = dict(
        id="trainer", device="mlx", fingerprint="one", versions={"unsloth": "test"}
    )
    monkeypatch.setattr(runtimes, "trainer_installation", lambda *_: dict(runtime))
    with TestClient(
        create_app(s.root, False, "token", ["read"]), base_url="http://localhost:8790"
    ) as mcp:
        result = mcp.post(
            "/mcp",
            headers={
                "Authorization": "Bearer token",
                "Accept": "application/json, text/event-stream",
            },
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "factory_preview", "arguments": {"params": params}},
            },
        )
        plan = result.json()["result"]["structuredContent"]["plan"]
    with TestClient(create_app(s.root, False)) as web:
        web.get("/")
        assert web.post("/api/factory_preview", json=params).json()["plan"] == plan
    assert plan["rows"][0]["eligible"]
    assert plan["rows"][0]["estimates"]["trainable_parameters"] == 1024
    assert plan["trainer_runtime"] == runtime
    assert plan["native_options"]["append_eos"] is False
    assert plan["native_options"]["eval_steps"] == 1
    assert plan["native_options"]["max_steps"] == 2
    assert not s.jobs()
    runtime["fingerprint"] = "two"
    with pytest.raises(ValueError, match="changed"):
        s.call("factory_launch", dict(params, expected_digest=plan["digest"]))
    monkeypatch.setattr(
        unsloth_jobs, "trainer_installation", runtimes.trainer_installation
    )
    with pytest.raises(ValueError, match="changed after preview"):
        unsloth_jobs.check_runtime(s, plan)
    assert not s.jobs()


@pytest.mark.parametrize(
    "invalid",
    [
        dict(device="cpu"),
        dict(quantization="cpu_int8_weight_only"),
        dict(trainer="automatic"),
        dict(dtype="float32"),
        dict(rank=True),
        dict(target_modules=["q_proj", "q_proj"]),
        dict(learning_rate=float("nan")),
        dict(trigger="unknown"),
        dict(device="cuda", selection="best_validation", steps=3, save_steps=2),
    ],
)
def test_unsupported_settings(invalid):
    with pytest.raises(ValueError):
        presets.compile_preset(invalid)


def test_mask_and_truncation():
    class Tokenizer:
        eos_token_id = 3

        def encode(self, text, add_special_tokens):
            assert not add_special_tokens
            return list(map(int, text.split()))

    rows = [dict(prompt="4 5", completion="6 7")]
    assert unsloth_jobs.examples(Tokenizer(), rows, 6) == [
        {"input_ids": [4, 5, 6, 7, 3], "labels": [-100, -100, 6, 7, 3]}
    ]
    with pytest.raises(ValueError, match="no supervised tokens"):
        unsloth_jobs.examples(Tokenizer(), rows, 2)


@pytest.mark.parametrize("action", ["factory_train", "trans_run"])
def test_native_checkpoint_recovery_and_changed_snapshot(tmp_path, action):
    s = Store(tmp_path)
    plan = {"method": "direct_sft", "digest": "frozen"}
    job = s.enqueue(action, {"plan": plan})
    group = "training" if action == "factory_train" else "transfers"
    root = s.root / group / job["id"] / "attempt-1"
    native = root / "native" / "checkpoint-1"
    native.mkdir(parents=True)
    config = dict(
        plan_digest="frozen",
        base_digest="base",
        preset=dict(trainer="unsloth", device="mlx", installation_id="trainer"),
    )
    (root / "train.json").write_text(json.dumps(config))
    (native / "adapter_config.json").write_text("{}")
    with pytest.raises(ValueError, match="Incomplete"):
        unsloth_jobs._checkpoint(root, config, 1)
    (native / "adapters.safetensors").write_bytes(b"fixture snapshot")
    (native / "optimizer_state.safetensors").write_bytes(b"private")
    check = unsloth_jobs._checkpoint(root, config, 1)
    assert not (check / "optimizer_state.safetensors").exists()
    params = dict(id=job["id"])
    (first,) = s.call("checkpoints", params)["items"]
    assert first["modes"] == ["warm_start", "restart"]
    with pytest.raises(ValueError, match="Unavailable"):
        s.call("recover_training", dict(params, **first, mode="exact"))
    (check / "adapters.safetensors").write_bytes(b"tampered")
    assert not s.call("checkpoints", params)["items"]
    with pytest.raises(ValueError, match="unavailable"):
        s.call("recover_training", dict(params, **first, mode="warm_start"))
