"""Hardware inventory reports observed resources and refuses wrong devices."""

import copy
import json
from types import SimpleNamespace

import pytest

from lorafactory import hardware, system
from lorafactory.store import Store


def test_nvidia_queries_visible_devices_without_fallback(monkeypatch):
    output = (
        "0, GPU-123456, NVIDIA A, 24576, 12000, 566.12\n"
        "1, GPU-abcdef, NVIDIA B, 16384, 14000, 566.12\n"
    )
    monkeypatch.setattr(hardware, "_command", lambda *_: output)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    devices = hardware._nvidia()
    assert [device["name"] for device in devices] == ["NVIDIA A", "NVIDIA B"]
    assert devices[0]["memory"] == 24576 * 1024**2
    assert devices[0]["memory_free"] == 12000 * 1024**2
    assert devices[0]["driver"] == "566.12"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abcd")
    assert [device["index"] for device in hardware._nvidia()] == [1]
    for value in ("-1", "", "MIG-unknown", "7", "0,0"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", value)
        assert hardware._nvidia() == []


def test_apple_reports_one_shared_memory_pool(monkeypatch):
    monkeypatch.setattr(hardware.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(hardware.platform, "machine", lambda: "arm64")
    monkeypatch.setattr(
        hardware.platform, "mac_ver", lambda: ("15.1", ("", "", ""), "arm64")
    )
    inventory = {
        "SPDisplaysDataType": [
            {"sppci_model": "Apple M3", "spdisplays_metal": "spdisplays_supported"}
        ]
    }
    monkeypatch.setattr(hardware, "_command", lambda *_: json.dumps(inventory))
    result = hardware._apple(64000)
    assert result == [
        {
            "id": "metal:0",
            "index": 0,
            "name": "Apple M3",
            "backend": "metal",
            "driver": None,
            "memory": 64000,
            "memory_free": None,
            "memory_type": "unified",
        }
    ]
    inventory["SPDisplaysDataType"][0]["spdisplays_metal"] = "spdisplays_not_supported"
    assert hardware._apple(64000) == []
    monkeypatch.setattr(hardware.platform, "machine", lambda: "x86_64")
    assert hardware._apple(64000) == []


def test_rocm_and_device_visibility(monkeypatch):
    record = {
        "card0": {
            "Card series": "Radeon RX",
            "VRAM Total Memory (B)": "1024",
            "VRAM Total Used Memory (B)": "256",
            "Driver version": "7.0",
        }
    }
    monkeypatch.setattr(hardware, "_command", lambda *_: json.dumps(record))
    monkeypatch.delenv("ROCR_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    (device,) = hardware._rocm()
    assert device["memory_free"] == 768 and device["backend"] == "rocm"
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    assert hardware._rocm() == []


@pytest.fixture
def resource_metadata():
    return {
        "name": "host",
        "memory": 1000,
        "os": {"system": "Darwin"},
        "capacity": {"cpu": 8, "ram": 600, "disk": 2000, "gpu": 1},
        "accelerators": [
            {
                "id": "metal:0",
                "name": "M3",
                "backend": "metal",
                "memory": 1000,
                "memory_free": None,
                "memory_type": "unified",
            }
        ],
        "telemetry": {"memory_available": 600},
        "reservations": [],
    }


def test_eligibility_never_switches_device_or_double_counts_unified_ram(
    resource_metadata,
):
    meta = resource_metadata
    assert not hardware.eligible(
        meta, {"device": "mlx", "ram": 100, "gpu_memory": 400, "cpu": 4}
    )
    assert any("cuda" in r for r in hardware.eligible(meta, {"device": "cuda"}))
    assert any(
        "accelerator memory" in r
        for r in hardware.eligible(meta, {"device": "metal", "gpu_memory": 601})
    )
    assert any(
        "shared unified" in r
        for r in hardware.eligible(
            meta, {"device": "metal", "ram": 300, "gpu_memory": 400}
        )
    )
    assert any(
        "other" in r
        for r in hardware.eligible(
            meta, {"device": "metal", "accelerator_ids": ["other"]}
        )
    )
    assert any(
        "platform" in r for r in hardware.eligible(meta, {"platform": "Windows"})
    )
    assert any(
        "reserved" in r
        for r in hardware.eligible(
            {**meta, "capacity": {**meta["capacity"], "gpu": 0}}, {"device": "metal"}
        )
    )
    assert any("Invalid" in r for r in hardware.eligible(meta, {"gpu_memory": True}))
    unavailable = copy.deepcopy(meta)
    unavailable["capacity"]["gpu"] = 1
    unavailable["reservations"] = [{"resources": {"gpu": 1}}]
    assert any(
        "device identity" in r
        for r in hardware.eligible(unavailable, {"device": "metal"})
    )
    assert any(
        "CPU" in r for r in hardware.eligible(meta, {"device": "cpu", "gpu_memory": 1})
    )


def test_snapshot_excludes_dynamic_memory_and_reservations(resource_metadata):
    before = hardware.stable(resource_metadata)
    after = copy.deepcopy(resource_metadata)
    after["telemetry"]["memory_available"] = 1
    after["capacity"]["ram"] = 1
    after["reservations"].append({"id": "x"})
    after["accelerators"][0]["memory_free"] = 123
    assert hardware.stable(after) == before
    after["accelerators"][0]["name"] = "M4"
    assert hardware.stable(after) != before


def test_machine_reports_installations_and_existing_reservations(tmp_path, monkeypatch):
    store = Store(tmp_path)
    fixed = {
        "cpu": {"model": "fixture", "logical": 8, "physical": 4},
        "os": {"system": "Linux"},
        "runtimes": {"torch": "1"},
        "total_memory": 1000,
    }
    monkeypatch.setattr(hardware, "_fixed", lambda: fixed)
    monkeypatch.setattr(
        hardware,
        "accelerators",
        lambda: [
            {
                "id": "GPU-1",
                "name": "card",
                "backend": "cuda",
                "memory": 512,
                "memory_free": 400,
                "memory_type": "dedicated",
            }
        ],
    )
    monkeypatch.setattr(
        hardware.psutil,
        "virtual_memory",
        lambda: SimpleNamespace(total=1000, available=600),
    )
    monkeypatch.setattr(
        hardware.shutil, "disk_usage", lambda _: SimpleNamespace(total=2000, free=1800)
    )
    store.put(
        "engine_installation",
        {"engine": "vllm", "tag": "v1", "target": "cuda", "status": "verified"},
    )
    store.put("engine_server", {"status": "running", "target": "cuda"})
    data = system.machine(store)
    assert data["capacity"] == {"cpu": 8, "ram": 600, "disk": 1800, "gpu": 0}
    assert data["installations"][0]["tag"] == "v1"
    assert data["reservations"][0]["kind"] == "engine_server"
    assert data["telemetry"]["gpu"] == [{"id": "GPU-1", "memory_free": 400}]
