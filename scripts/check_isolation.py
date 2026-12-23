"""Run real GPT-2 adapter-switch isolation and concurrent-session probe."""

import json
import sys
import tempfile
from pathlib import Path

from lorafactory.catalog import Catalog
from lorafactory.runner import run_once
from lorafactory.store import Store

source = json.loads(Path(sys.argv[1]).read_text())
old = Store(source["data_dir"])
old_catalog = Catalog(old)
base_path = old_catalog.get_asset(source["target"])["replica"]["path"]
a_path = old_catalog.get_asset(source["adapters"]["direct_sft"])["replica"]["path"]
b_path = old_catalog.get_asset(source["adapters"]["trans_lora"])["replica"]["path"]
with tempfile.TemporaryDirectory(prefix="lorafactory-isolation-") as tmp:
    store = Store(Path(tmp) / "data")
    catalog = Catalog(store)
    base = catalog.import_local(base_path, "model")
    a = catalog.import_local(a_path, "adapter", metadata={"target_base_id": base["id"]})
    b = catalog.import_local(b_path, "adapter", metadata={"target_base_id": base["id"]})
    job = store.call(
        "benchmark_isolation_probe",
        {
            "base_id": base["id"],
            "adapter_a": a["id"],
            "adapter_b": b["id"],
            "prompt": "hello",
        },
    )
    job = run_once(store)
    assert job["status"] == "succeeded", job
    result = job["result"]
    assert result["passed"], result
    assert (
        len(result["evidence"]["switching"]) == 5
        and len(result["evidence"]["concurrent"]) == 2
    )
    print(json.dumps(result["evidence"]))
