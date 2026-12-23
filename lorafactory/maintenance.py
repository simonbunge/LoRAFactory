"""Offline snapshot and in-place recovery to a missing original workspace."""

import hashlib
import json
import shutil
import sqlite3
from pathlib import Path

from .store import Store, encode


def inventory(directory):
    result = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        with path.open("rb") as f:
            result[str(path.relative_to(directory))] = hashlib.file_digest(
                f, "sha256"
            ).hexdigest()
    return result


def backup(root, destination):
    from .main import owner

    root = root.expanduser().resolve()
    destination = destination.expanduser().resolve()
    if not (root / "factory.sqlite3").is_file():
        raise ValueError("No workspace database")
    if destination.exists() or destination.is_relative_to(root):
        raise ValueError("Choose a new directory outside this workspace")
    store = Store(root)
    with owner(store):
        destination.mkdir(mode=0o700, parents=True)
        copy = destination / "workspace"

        def ignore(directory, names):
            return (
                {
                    ".owner",
                    "factory.sqlite3",
                    "factory.sqlite3-shm",
                    "factory.sqlite3-wal",
                    "hub",
                }
                if Path(directory) == root
                else set()
            )

        shutil.copytree(root, copy, ignore=ignore, symlinks=True)
        db = sqlite3.connect(copy / "factory.sqlite3")
        try:
            with store.db() as source:
                source.backup(db)
        finally:
            db.close()
        (destination / "inventory.json").write_text(
            encode({"root": str(root), "files": inventory(copy)})
        )


def restore(root, directory):
    from .catalog import Catalog
    from .runner import reconcile

    root = root.expanduser().resolve()
    data = json.loads((directory / "inventory.json").read_text())
    if root.exists() or str(root) != data["root"]:
        raise ValueError(
            "Restore requires the missing original workspace path. Preserve the existing workspace first."
        )
    if inventory(directory / "workspace") != data["files"]:
        raise ValueError("Backup integrity check failed")
    shutil.copytree(directory / "workspace", root, symlinks=True)
    s = Store(root)
    reconcile(s, True)
    catalog = Catalog(s)
    for asset in catalog.list_assets():
        catalog.verify(asset["id"])
