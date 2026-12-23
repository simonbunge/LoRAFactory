"""Validate the browser smoke check's source and result contract without hardware."""

import copy

import pytest

from tests.browser_unsloth_check import check_training, source_context


class FixtureStore:
    def __init__(self, device):
        installation_id = "fixture-installation"
        self.training = {
            "backend": f"unsloth-{device}",
            "trainer_installation_id": installation_id,
            "selected_step": 3,
            "load_check": {
                "loaded": True,
                "native_checkpoint_match": True,
                "logit_max_abs_delta": 0.01,
            },
        }
        self.plan = {
            "digest": "fixture-plan",
            "preset": {
                "trainer": "unsloth",
                "device": device,
                "installation_id": installation_id,
            },
            "trainer_runtime": {"id": installation_id, "device": device},
        }
        self.source = {
            "status": "succeeded",
            "action": "factory_train",
            "payload": {"plan": self.plan},
            "result": {"training": self.training, "asset": {"id": "fixture-adapter"}},
        }
        self.installation = {
            "id": installation_id,
            "status": "verified",
            "role": "trainer",
            "recipe": {"id": f"unsloth-{device}", "device": device},
            "probes": [{"result": {"device": device}}],
        }
        self.previous = {
            "fixture": "random tiny local Llama, synthetic",
            "runtime_installation": installation_id,
            "probe": {"device": device},
            "direct_sft": {
                "none": {
                    "job_id": "source",
                    "adapter_id": "fixture-adapter",
                    "plan_digest": "fixture-plan",
                    "training": copy.deepcopy(self.training),
                }
            },
        }

    def job(self, job_id):
        assert job_id == "source"
        return self.source

    def jobs(self):
        return [self.source]

    def get(self, installation_id, kind):
        assert installation_id == self.installation["id"] and kind == "installation"
        return self.installation


@pytest.mark.parametrize("device", ["mlx", "cuda"])
@pytest.mark.parametrize("explicit_evidence", [True, False])
def test_source_context_accepts_recorded_device(device, explicit_evidence):
    store = FixtureStore(device)
    if explicit_evidence:
        store.previous.update(device=device, backend=f"unsloth-{device}")
    original, actual, installation = source_context(store, store.previous, device)
    assert original is store.plan
    assert actual == device and installation == "fixture-installation"


@pytest.mark.parametrize("device", ["mlx", "cuda"])
def test_source_context_rejects_other_device_or_failed_source(device):
    store = FixtureStore(device)
    store.previous["backend"] = "unsloth-different"
    with pytest.raises(ValueError, match="Evidence does not match"):
        source_context(store, store.previous)
    store.previous.pop("backend")
    store.source["status"] = "failed"
    with pytest.raises(ValueError, match="Source training job did not succeed"):
        source_context(store, store.previous)


@pytest.mark.parametrize(
    "field,value",
    [
        ("loaded", False),
        ("native_checkpoint_match", False),
        ("logit_max_abs_delta", 0),
        ("logit_max_abs_delta", float("nan")),
        ("logit_max_abs_delta", float("inf")),
    ],
)
def test_training_verification_rejects_ineffective_or_unmatched_adapters(field, value):
    training = FixtureStore("cuda").training
    training["load_check"][field] = value
    with pytest.raises(ValueError, match="PEFT verification failed"):
        check_training(training, "cuda", "fixture-installation")


def test_source_context_rejects_stale_installation_or_mismatched_runtime():
    store = FixtureStore("mlx")
    store.installation["status"] = "failed"
    with pytest.raises(ValueError, match="installation is not verified"):
        source_context(store, store.previous)
    store.installation["status"] = "verified"
    store.plan["trainer_runtime"]["id"] = "other"
    with pytest.raises(ValueError, match="Frozen trainer runtime"):
        source_context(store, store.previous)
