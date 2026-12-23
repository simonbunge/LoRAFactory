"""Content-addressed, pickle-free cache of thin SVD factors."""

import hashlib
import os
import tempfile
import zipfile
from pathlib import Path


def decompose(weight, rank, module, cache):
    import numpy as np

    key = hashlib.sha256(
        repr(
            ("svd-v1", module, weight.shape, weight.dtype.str, rank, np.__version__)
        ).encode()
    )
    key.update(memoryview(np.ascontiguousarray(weight)).cast("B"))

    def checksum(*arrays):
        digest = key.copy()
        for a in arrays:
            digest.update(memoryview(np.ascontiguousarray(a)).cast("B"))
        return digest.hexdigest()

    if cache:
        root = Path(cache)
        root.mkdir(exist_ok=True, parents=True)
        dest = root / (key.hexdigest() + ".npz")
        try:
            with np.load(dest, allow_pickle=False) as item:
                values = item["u"], item["s"], item["vh"]
                if checksum(*values) == str(item["digest"]):
                    return (*values, True)
        except (KeyError, ValueError, OSError, EOFError, zipfile.BadZipFile):
            pass
    u, s, vh = np.linalg.svd(weight, full_matrices=False)
    u, s, vh = u[:, :rank], s[:rank], vh[:rank]
    if cache:
        with tempfile.NamedTemporaryFile(dir=root, delete=False) as f:
            np.savez(f, u=u, s=s, vh=vh, digest=checksum(u, s, vh))
        os.replace(f.name, dest)
    return u, s, vh, False
