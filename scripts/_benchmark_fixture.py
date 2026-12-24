"""Resolve the local target and adapter in a generated SFT and imported-adapter fixture."""

import json
from pathlib import Path

from lorafactory.catalog import Catalog
from lorafactory.store import Store


def fixture_paths(evidence_path, *, include_adapter=False):
    evidence = json.loads(Path(evidence_path).read_text())
    data_dir = Path(evidence["data_dir"]).expanduser()
    if not (data_dir / "factory.sqlite3").is_file():
        raise ValueError(f"Fixture workspace is unavailable: {data_dir}")
    catalog = Catalog(Store(data_dir))

    def local_path(asset_id):
        replica = catalog.get_asset(asset_id).get("replica")
        if not replica or replica.get("status") != "verified":
            raise ValueError(f"Fixture asset {asset_id} has no verified replica")
        path = Path(replica["path"])
        if not path.exists():
            raise ValueError(f"Fixture asset is unavailable: {path}")
        return path

    base = local_path(evidence["target"])
    adapter = (
        local_path(evidence["adapters"]["direct_sft"]) if include_adapter else None
    )
    return base, adapter
