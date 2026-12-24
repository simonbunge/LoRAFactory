"""Run real queued PEFT and compare exact recovery with uninterrupted training."""

import json
import os
import tempfile
from pathlib import Path

os.environ.update(HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1")
if __package__:
    from ._fixture_approvals import review_store_outputs
else:
    from _fixture_approvals import review_store_outputs

from lorafactory.catalog import Catalog
from lorafactory.ml_cli import fixture
from lorafactory.runner import run_once
from lorafactory.store import Store


def run(root):
    store = Store(root)
    catalog = Catalog(store)
    fixture(store.imports / "tiny")
    bases = []
    for name in ["first", "second"]:
        (store.imports / "tiny" / "name.txt").write_text(name)
        bases.append(
            catalog.import_local(str(store.imports / "tiny"), "model", name=name)["id"]
        )
    data = store.imports / "train.jsonl"
    data.write_text(
        json.dumps({"prompt": "question one", "completion": "yes"})
        + "\n"
        + json.dumps({"prompt": "question two", "completion": "no"})
    )
    inputs = {"dataset_id": catalog.import_local(str(data), "dataset")["id"]}
    prepared = store.call(
        "data_prepare",
        dict(inputs, expected_digest=store.call("data_inspect", inputs)["digest"]),
    )["data"]
    mix = store.call(
        "mix_create", {"items": [{"data_id": prepared["id"]}], "draws": 4}
    )["mix"]
    specialist = store.call(
        "specialist_create", {"name": "Tiny check", "mix_id": mix["id"]}
    )["specialist"]
    payload = {
        "target_ids": bases,
        "specialist_id": specialist["id"],
        "preset": {
            "trainer": "cpu_reference",
            "steps": 4,
            "save_steps": 2,
            "dropout": 0.1,
        },
    }
    plan = store.call("factory_preview", payload)["plan"]
    batch = store.call("factory_launch", dict(payload, expected_digest=plan["digest"]))
    assert len(batch["jobs"]) == 2
    first = run_once(store)
    assert first["status"] == "succeeded", store.events()
    review_store_outputs(store, [first["id"]], "adapter", 1)
    second = run_once(store)
    assert second["status"] == "succeeded", store.events()
    review_store_outputs(store, [second["id"]], "adapter", 1)
    cp = store.call("checkpoints", {"id": first["id"]})["items"][-1]
    assert cp["step"] == 2 and cp["modes"] == ["exact", "warm_start", "restart"]
    store.call("recover_training", dict(cp, id=first["id"], mode="exact"))
    resumed = run_once(store)
    assert resumed["status"] == "succeeded", store.events()
    review_store_outputs(store, [resumed["id"]], "adapter", 1)
    assert (
        resumed["result"]["training"]["losses"] == first["result"]["training"]["losses"]
    )

    def weights(job):
        return (
            Path(job["result"]["training"]["output"]) / "adapter_model.safetensors"
        ).read_bytes()

    assert weights(resumed) == weights(first)
    import threading
    import time

    interruption = {
        **payload,
        "target_ids": [bases[0]],
        "preset": {"trainer": "cpu_reference", "steps": 100, "save_steps": 5},
    }
    review = store.call("factory_preview", interruption)["plan"]
    queued = store.call(
        "factory_launch", dict(interruption, expected_digest=review["digest"])
    )["jobs"][0]
    root = store.root / "training" / queued["id"] / "attempt-1" / "checkpoints"
    worker = threading.Thread(target=run_once, args=(store,))
    worker.start()
    until = time.monotonic() + 60
    while not any(root.glob("5-*")) and worker.is_alive() and time.monotonic() < until:
        time.sleep(0.01)
    store.call("control", {"id": queued["id"], "action": "cancel"})
    worker.join(10)
    assert not worker.is_alive() and store.job(queued["id"])["status"] == "cancelled"
    interrupted = store.call("checkpoints", {"id": queued["id"]})["items"][-1]
    assert (
        interrupted["modes"] == ["exact", "warm_start", "restart"]
        and interrupted["step"] == 5
    )
    store.call("recover_training", dict(interrupted, id=queued["id"], mode="exact"))
    complete = run_once(store)
    assert (
        complete["status"] == "succeeded"
        and complete["result"]["training"]["steps"] == 100
    ), complete
    review_store_outputs(store, [complete["id"]], "adapter", 1)
    print(
        "Cancelled a live training process after step 5. Exact recovery finished 100 steps."
    )
    print(
        "Two jobs succeeded. Step 2 exact recovery matched 4 losses and adapter weights byte for byte."
    )


with tempfile.TemporaryDirectory(prefix="lf-resume-") as root:
    run(root)
