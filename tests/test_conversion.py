"""Real tiny PEFT conversion and merge through the durable queue."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("transformers")

from lorafactory.catalog import Catalog
from lorafactory.conversion import handle
from lorafactory.ml_cli import fixture, train
from lorafactory.runner import run_once
from lorafactory.store import Store


def test_convert_and_merge_with_independent_reload(tmp_path):
    from safetensors import safe_open

    base_path, adapter_path = tmp_path / "base", tmp_path / "adapter"
    fixture(base_path)
    train(
        {
            "base": str(base_path),
            "output": str(adapter_path),
            "rows": [{"prompt": "question", "completion": "answer"}],
            "preset": {"steps": 1, "rank": 2, "alpha": 4, "target_modules": ["c_attn"]},
        }
    )
    store = Store(tmp_path / "data")
    catalog = Catalog(store)
    base = catalog.import_local(str(base_path), "model")
    adapter = catalog.import_local(
        str(adapter_path),
        "adapter",
        metadata={"target_base_id": base["id"], "production_method": "direct_sft"},
    )
    for method, dtype in [
        ("adapter_dtype", "float32"),
        ("adapter_dtype", "float16"),
        ("adapter_dtype", "bfloat16"),
        ("merge", None),
    ]:
        params = {
            "method": method,
            "base_id": base["id"],
            "adapter_id": adapter["id"],
            "dtype": dtype,
        }
        plan = handle(store, "conversion_preview", params)["plan"]
        job = handle(
            store, "conversion_launch", {**params, "expected_digest": plan["digest"]}
        )["job"]
        result = run_once(store)
        assert result["id"] == job["id"] and result["status"] == "succeeded", result
        assert result["result"]["verification"]["loaded"]
        output = result["result"]["asset"]
        if method == "adapter_dtype":
            assert output["metadata"]["target_base_id"] == base["id"]
            assert (
                output["metadata"]["source_adapter_digest"]
                == adapter["manifest_digest"]
            )
            filename = output["replica"]["path"] + "/adapter_model.safetensors"
            with safe_open(filename, framework="pt") as tensors:
                assert {
                    tensors.get_slice(key).get_dtype() for key in tensors.keys()
                } == {{"float32": "F32", "float16": "F16", "bfloat16": "BF16"}[dtype]}
        else:
            assert output["kind"] == "model"
            assert output["metadata"]["merged_adapter_id"] == adapter["id"]
