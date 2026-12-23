import pytest

from lorafactory.catalog import Catalog
from lorafactory.maintenance import backup, restore
from lorafactory.store import Store


def test_backup(tmp_path):
    root = tmp_path / "active"
    dest = tmp_path / "backup"
    s = Store(root)
    data = s.imports / "sample.jsonl"
    data.write_text("{}")
    asset = Catalog(s).import_local(str(data), "dataset")
    backup(root, dest)
    with pytest.raises(ValueError):
        restore(root, dest)
    root.rename(tmp_path / "preserved")
    restore(root, dest)
    assert (
        Catalog(Store(root)).get_asset(asset["id"])["replica"]["status"] == "verified"
    )
    root.rename(tmp_path / "recovered")
    (dest / "workspace" / "imports" / "sample.jsonl").write_text("damage")
    with pytest.raises(ValueError, match="integrity"):
        restore(root, dest)
