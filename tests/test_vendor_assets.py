"""Guard the integrity and completeness of the bundled browser distribution."""

import hashlib
import json
from pathlib import Path


def test_vendor_manifest_and_licenses():
    project = Path(__file__).resolve().parents[1]
    root = project / "lorafactory" / "static" / "vendor"
    manifest = json.loads((project / "evidence" / "vendor-manifest.json").read_text())
    actual = {
        path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_file()
    }
    assert actual == set(manifest["files"])
    for name, item in manifest["files"].items():
        data = (root / name).read_bytes()
        assert len(data) == item["bytes"], name
        assert hashlib.sha256(data).hexdigest() == item["sha256"], name
    for name in (
        "vue/LICENSE",
        "primevue/LICENSE.md",
        "primeicons/LICENSE",
        "perspective/perspective/LICENSE",
        "perspective/viewer/LICENSE",
        "perspective/datagrid/LICENSE",
        "perspective/d3fc/LICENSE",
    ):
        assert (root / name).is_file() and (root / name).stat().st_size > 100
    for name in (
        "perspective/perspective/perspective.cpp.wasm",
        "perspective/perspective/perspective.worker.js",
        "perspective/viewer/perspective_bg.wasm",
    ):
        assert (root / name).is_file()
