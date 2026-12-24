"""One server or worker per workspace."""

import contextlib
import errno
import os
import sys


@contextlib.contextmanager
def owner(store, windows=sys.platform == "win32"):
    with (store.root / ".owner").open("a+b") as f:
        if windows:
            import msvcrt

            # All processes lock the same byte, including on a new workspace.
            f.seek(0, os.SEEK_END)
            if f.tell() == 0:
                f.write(b"\0")
                f.flush()
            f.seek(0)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise RuntimeError(
                        "Another scheduler owns this data directory"
                    ) from exc
                raise
            try:
                yield
            finally:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(
                    "Another scheduler owns this data directory"
                ) from exc
            yield
