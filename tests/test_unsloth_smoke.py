"""Smoke test dispatch and evidence contracts. No accelerator is simulated as verified hardware."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from lorafactory import presets, runtimes
from scripts import check_unsloth as smoke


def host(monkeypatch, system, arch, release="15.0"):
    monkeypatch.setattr(
        runtimes,
        "platform",
        SimpleNamespace(
            system=lambda: system,
            machine=lambda: arch,
            mac_ver=lambda: (release,),
            platform=lambda: f"{system}-{arch}",
        ),
    )


@pytest.mark.parametrize(
    "system,arch,device,other",
    [
        ("Linux", "x86_64", "cuda", "mlx"),
        ("Windows", "AMD64", "cuda", "mlx"),
        ("Darwin", "arm64", "mlx", "cuda"),
    ],
)
def test_auto_and_explicit_device_use_the_same_recipe(
    tmp_path, monkeypatch, system, arch, device, other
):
    host(monkeypatch, system, arch)
    selected = runtimes.select_trainer_recipe()
    assert selected == runtimes.select_trainer_recipe(device)
    assert selected["device"] == presets.compile_preset({})["device"] == device
    run = Mock()
    monkeypatch.setattr(smoke, "run_checks", run)
    for flag in ([], ["--device", device]):
        smoke.main([str(tmp_path), "--trans", "--restart", *flag])
        _, recipe, args = run.call_args.args
        assert recipe == selected and args.trans and args.recovery == "restart"
    with pytest.raises(SystemExit, match="2"):
        smoke.main([str(tmp_path), "--device", other])
    assert run.call_count == 2


@pytest.mark.parametrize(
    "system,arch,release",
    [
        ("Darwin", "arm64", "14"),
        ("Darwin", "x86_64", "15"),
        ("Linux", "aarch64", ""),
        ("Windows", "ARM64", ""),
    ],
)
def test_no_implicit_fallback_on_unsupported_hosts(monkeypatch, system, arch, release):
    host(monkeypatch, system, arch, release)
    with pytest.raises(ValueError, match="No compatible"):
        runtimes.select_trainer_recipe()
    with pytest.raises(ValueError, match="No compatible"):
        presets.compile_preset({})
    assert presets.compile_preset({"trainer": "cpu_reference"})["device"] == "cpu"


def test_ambiguous_device_and_unsupported_recovery_are_side_effect_free(
    tmp_path, monkeypatch, capsys
):
    host(monkeypatch, "Linux", "x86_64")
    path = tmp_path / "new"
    with pytest.raises(SystemExit, match="2"):
        smoke.main([str(path), "--device", "cuda", "--warm-start"])
    assert "does not support warm_start" in capsys.readouterr().err
    recipes = [dict(r, supported=True) for r in runtimes.trainer_recipes()]
    monkeypatch.setattr(runtimes, "trainer_recipes", lambda: recipes)
    with pytest.raises(SystemExit, match="2"):
        smoke.main([str(path)])
    assert "explicitly" in capsys.readouterr().err
    assert not path.exists()


def test_windows_cuda_uses_reviewed_gpu_wheels(monkeypatch):
    host(monkeypatch, "Windows", "AMD64")
    recipe = runtimes.select_trainer_recipe()
    assert {
        "torch==2.14.1+cu130",
        "torchvision==0.29.1+cu130",
        "triton-windows==3.9.0.post30",
    }.issubset(recipe["packages"])
    assert recipe["wheel_sources"] == [
        "--find-links",
        "https://download.pytorch.org/whl/cu130/torch/",
        "--find-links",
        "https://download.pytorch.org/whl/cu130/torchvision/",
    ]
    assert " ".join(recipe["wheel_sources"]) in recipe["commands"][1]
    host(monkeypatch, "Linux", "x86_64")
    linux = runtimes.select_trainer_recipe()
    assert linux["wheel_sources"] == []
    assert "torch==2.14.1" in linux["packages"]


def test_evidence_masks_native_and_portable_paths(tmp_path):
    root = tmp_path / "essai-巴黎"
    root.mkdir()
    path = smoke.write_evidence(
        root, {"native": str(root), "portable": root.as_posix()}
    )
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "native": "<scratch>",
        "portable": "<scratch>",
    }


@pytest.mark.parametrize("device,other", [("mlx", "cuda"), ("cuda", "mlx")])
def test_install_and_reprobe_are_bound_to_the_selected_device(
    monkeypatch, device, other
):
    recipe = dict(runtimes.trainer_recipe(device), supported=True)
    installation = dict(
        id="selected",
        status="verified",
        recipe=recipe,
        probes=[
            dict(
                result=dict(
                    device=device,
                    name="test double",
                    training=dict(steps=1, logit_max_abs_delta=0.01),
                )
            )
        ],
    )
    store = Mock()
    store.list.return_value = [
        dict(status="verified", recipe=runtimes.trainer_recipe(other))
    ]
    store.call.side_effect = [dict(recipe=recipe, digest="frozen"), dict(id="new")]
    runner = Mock(return_value=installation)
    monkeypatch.setattr(smoke, "run_job", runner)
    assert smoke.runtime(store, recipe) == installation
    store.call.assert_called_with(
        "runtime_install", {"id": recipe["id"], "digest": "frozen"}
    )
    store.list.return_value.append(installation)
    store.call.side_effect = [dict(id="probe")]
    runner.side_effect = RuntimeError("probe failed")
    with pytest.raises(RuntimeError, match="probe failed"):
        smoke.runtime(store, recipe)
    store.call.assert_called_with("runtime_probe", {"id": "selected"})
    assert store.call.call_count == 3


@pytest.mark.parametrize("device", ["mlx", "cuda"])
def test_direct_and_trans_use_the_verified_installation(monkeypatch, device):
    recipe = runtimes.trainer_recipe(device)
    installation = dict(recipe=recipe, id="verified")
    store = Mock()
    store.call.side_effect = [dict(plan=dict(digest="p")), dict(job=dict(id="j"))]
    monkeypatch.setattr(smoke, "run_job", lambda *_: {"kit": {"id": "kit"}})
    monkeypatch.setattr(smoke, "launch", lambda store, payload: payload)
    base, data = dict(id="model"), dict(id="input")
    direct = smoke.direct(store, base, data, installation, "4bit")
    transfer = smoke.trans(store, data, base, {"id": "a"}, {"id": "t"}, installation)
    for payload in (direct, transfer):
        assert payload["preset"]["device"] == device
        assert payload["preset"]["installation_id"] == "verified"
    assert direct["preset"]["quantization"] == "4bit"
    assert transfer["preset"]["selection"] == "final"


@pytest.mark.parametrize("device", ["mlx", "cuda"])
def test_checkpoint_validation_is_capability_aware(tmp_path, monkeypatch, device):
    recipe = runtimes.trainer_recipe(device)
    modes = ["warm_start", "restart"] if device == "mlx" else ["restart"]
    store = Mock()
    store.call.return_value = {"items": [dict(step=i, modes=modes) for i in [3, 2, 1]]}
    asset = dict(
        kind="adapter",
        id="asset",
        replica=dict(status="verified", path="catalogue"),
        metadata=dict(
            training_device=device,
            training_precision="float16",
            training_quantization="4bit",
            trainer_installation_id="verified",
            selected_step=2,
        ),
    )
    catalog = Mock()
    catalog.verify.return_value = asset
    monkeypatch.setattr(smoke, "Catalog", lambda _: catalog)
    reload = Mock(return_value={"max_absolute_difference": 0.1})
    monkeypatch.setattr(smoke, "verify_peft_logits", reload)
    training = dict(
        backend=recipe["id"],
        trainer_installation_id="verified",
        steps=3,
        selected_step=2,
        losses=[2.0, 1.0, 0.9],
        validation=[
            dict(step=i, validation_loss=x) for i, x in enumerate([2.0, 1.0, 1.5], 1)
        ],
        load_check=dict(
            loaded=True, native_checkpoint_match=True, logit_max_abs_delta=0.1
        ),
    )
    result = dict(training=training, job_id="j", plan_digest="d", asset=asset)
    args = (
        store,
        tmp_path,
        result,
        dict(recipe=recipe, id="verified"),
        "4bit",
        3,
        True,
    )
    assert smoke.check_result(*args)["training"]["selected_step"] == 2
    reload.assert_called_once_with(tmp_path, "catalogue")
    training["selected_step"] = 1
    with pytest.raises(ValueError, match="lowest validation"):
        smoke.check_result(*args)
    store.call.return_value["items"][0]["modes"] = ["exact"]
    with pytest.raises(ValueError, match="recovery modes"):
        smoke.check_result(*args)


def test_failed_probe_cannot_reuse_success_evidence(monkeypatch, tmp_path):
    path = tmp_path / "unsloth-evidence.json"
    path.write_text('{"status":"succeeded"}')
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    monkeypatch.setattr(
        smoke, "runtime", Mock(side_effect=RuntimeError("device unavailable"))
    )
    with pytest.raises(RuntimeError, match="device unavailable"):
        smoke.run_checks(
            tmp_path, runtimes.trainer_recipe("cuda"), SimpleNamespace(device="auto")
        )
    evidence = json.loads(path.read_text())
    assert evidence["status"] == "failed" and evidence["backend"] == "unsloth-cuda"
    assert evidence["direct_sft"] == {}
