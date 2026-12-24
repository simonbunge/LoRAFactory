"""Scheduler ownership and process shutdown across the supported host families."""

import errno
import os
import subprocess
import sys
from types import SimpleNamespace

import psutil
import pytest

from lorafactory import main, runner
from lorafactory.store import Store


def test_explicit_workspace_needs_no_user_profile(tmp_path, monkeypatch):
    import uvicorn

    def no_home():
        raise RuntimeError("No user profile")

    monkeypatch.setattr(main.Path, "home", staticmethod(no_home))
    monkeypatch.setattr(sys, "argv", ["lorafactory", "--data-dir", str(tmp_path)])
    launched = []
    monkeypatch.setattr(
        uvicorn, "run", lambda app, **kwargs: launched.append(app.state.store.root)
    )
    main.main()
    assert launched == [tmp_path.resolve()]


def test_owner_blocks_a_second_process_and_releases(tmp_path):
    store = Store(tmp_path)
    command = [
        sys.executable,
        "-c",
        "from lorafactory.main import owner; from lorafactory.store import Store; "
        "import sys; owner(Store(sys.argv[1])).__enter__()",
        str(tmp_path),
    ]
    with main.owner(store):
        blocked = subprocess.run(command, capture_output=True, text=True)
        assert blocked.returncode != 0
        assert "Another scheduler owns this data directory" in blocked.stderr
    released = subprocess.run(command, capture_output=True, text=True)
    assert released.returncode == 0, released.stderr


def test_tokenizer_preserves_host_settings_in_offline_process(tmp_path, monkeypatch):
    from lorafactory import data

    store = SimpleNamespace(
        root=tmp_path,
        get=lambda *_: {"train": [{"prompt": "one", "completion": "yes"}]},
    )
    monkeypatch.setattr(data, "_resolve", lambda *_: (None, tmp_path))
    monkeypatch.setenv("SYSTEMROOT", r"C:\Windows")
    monkeypatch.setenv("WINDIR", r"C:\Windows")
    monkeypatch.setenv("UNRELATED_PRIVATE_VALUE", "private")
    captured = {}

    def inspect_environment(*_, **kwargs):
        captured.update(kwargs["env"])
        return SimpleNamespace(returncode=0, stdout="{}")

    monkeypatch.setattr(data.subprocess, "run", inspect_environment)
    data.handle(store, "data_tokens", {"data_id": "rows", "base_id": "model"})
    assert captured["SYSTEMROOT"] == captured["WINDIR"] == r"C:\Windows"
    assert captured["HF_HUB_OFFLINE"] == "1"
    assert captured["HF_HOME"].startswith(str(tmp_path))
    assert "UNRELATED_PRIVATE_VALUE" not in captured


def test_windows_owner_locks_same_byte_and_releases(tmp_path, monkeypatch):
    calls = []
    held = set()

    def locking(fd, mode, length):
        calls.append((mode, length, os.lseek(fd, 0, os.SEEK_CUR)))
        if mode == 1:
            if held:
                raise OSError(errno.EACCES, "locked")
            held.add(fd)
        else:
            held.remove(fd)

    monkeypatch.setattr(main, "_WINDOWS", True)
    monkeypatch.setitem(
        sys.modules, "msvcrt", SimpleNamespace(locking=locking, LK_NBLCK=1, LK_UNLCK=2)
    )
    store = Store(tmp_path)
    with main.owner(store):
        with pytest.raises(RuntimeError, match="Another scheduler"):
            with main.owner(store):
                pass
    with main.owner(store):
        pass
    assert calls == [(1, 1, 0), (1, 1, 0), (2, 1, 0), (1, 1, 0), (2, 1, 0)]


@pytest.mark.parametrize(
    "command",
    [
        ["python", "-m", "lorafactory.runner", "state", "other", "1"],
        ["python", "-c", "something", "state", "expected", "1"],
        ["python", "-m", "lorafactory.runner"],
    ],
)
def test_unrelated_process_is_never_stopped(command, monkeypatch):
    monkeypatch.setattr(
        runner.psutil,
        "Process",
        lambda _: SimpleNamespace(
            cmdline=lambda: command,
            is_running=lambda: True,
            children=lambda **_: pytest.fail("Unrelated PID inspected"),
        ),
    )
    monkeypatch.setattr(
        runner.os, "killpg", lambda *args: pytest.fail("PID signalled"), raising=False
    )
    runner.stop_group(12345, "expected")


@pytest.mark.parametrize("survivor", ["zombie", "exits_during_signal", "alive"])
def test_posix_group_escalation_checks_live_descendants(monkeypatch, survivor):
    signals = []
    child = SimpleNamespace(
        is_running=lambda: True,
        status=lambda: (
            psutil.STATUS_ZOMBIE
            if survivor == "zombie"
            or (survivor == "exits_during_signal" and len(signals) == 2)
            else psutil.STATUS_RUNNING
        ),
    )
    root = SimpleNamespace(
        cmdline=lambda: ["python", "-m", "lorafactory.runner", "state", "job", "1"],
        is_running=lambda: True,
        status=lambda: psutil.STATUS_ZOMBIE,
        children=lambda recursive: [child],
    )

    def send(pid, sig):
        signals.append(sig)
        if sig == 9:
            raise PermissionError("denied")

    monkeypatch.setattr(runner, "_WINDOWS", False)
    monkeypatch.setattr(runner, "signal", SimpleNamespace(SIGTERM=15, SIGKILL=9))
    monkeypatch.setattr(runner.psutil, "Process", lambda _: root)
    monkeypatch.setattr(runner.os, "getpgid", lambda pid: pid, raising=False)
    monkeypatch.setattr(runner.os, "killpg", send, raising=False)
    monkeypatch.setattr(runner.time, "sleep", lambda _: None)
    if survivor == "alive":
        with pytest.raises(PermissionError, match="denied"):
            runner.stop_group(123, "job")
    else:
        runner.stop_group(123, "job")
    assert signals == ([15] if survivor == "zombie" else [15, 9])


def test_windows_stops_descendants_before_root_and_kills_survivors(monkeypatch):
    events = []

    class Process:
        def __init__(self, name):
            self.name = name

        def cmdline(self):
            return ["python", "-m", "lorafactory.runner", "state", "job", "1"]

        def is_running(self):
            return True

        def children(self, recursive):
            assert recursive
            return [Process("child"), Process("grandchild")]

        def terminate(self):
            events.append(("terminate", self.name))

        def kill(self):
            events.append(("kill", self.name))

    def wait(processes, timeout):
        events.append(("wait", timeout))
        return ([], [processes[0]]) if len(processes) > 1 else (processes, [])

    monkeypatch.setattr(runner, "_WINDOWS", True)
    monkeypatch.setattr(runner.psutil, "Process", lambda _: Process("root"))
    monkeypatch.setattr(runner.psutil, "wait_procs", wait)
    runner.stop_group(123, "job")
    assert events == [
        ("terminate", "grandchild"),
        ("terminate", "child"),
        ("terminate", "root"),
        ("wait", 2),
        ("kill", "grandchild"),
        ("wait", 2),
    ]


def test_windows_does_not_report_success_if_process_remains_alive(monkeypatch):
    process = SimpleNamespace(
        cmdline=lambda: ["python", "-m", "lorafactory.runner", "state", "job", "1"],
        is_running=lambda: True,
        children=lambda recursive: [],
        terminate=lambda: None,
        kill=lambda: None,
    )
    monkeypatch.setattr(runner, "_WINDOWS", True)
    monkeypatch.setattr(runner.psutil, "Process", lambda _: process)
    monkeypatch.setattr(
        runner.psutil, "wait_procs", lambda processes, timeout: ([], processes)
    )
    with pytest.raises(RuntimeError, match="Unable to stop all processes"):
        runner.stop_group(123, "job")


def test_windows_job_creation_preserves_minimal_host_environment(tmp_path, monkeypatch):
    from lorafactory.system import machine

    store = Store(tmp_path)
    machine(store)  # Resolve platform details before replacing Popen.
    job = store.call("worker_probe", {"worker_id": "local"})
    captured = {}

    class Process:
        pid = 12345
        stdout = iter(())
        returncode = 0

        def poll(self):
            return 0

    def spawn(*args, **kwargs):
        captured.update(kwargs)
        return Process()

    monkeypatch.setattr(runner, "_WINDOWS", True)
    monkeypatch.setattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 512, raising=False)
    monkeypatch.setattr(subprocess, "Popen", spawn)
    monkeypatch.setenv("SYSTEMROOT", r"C:\Windows")
    monkeypatch.setenv("TEMP", r"C:\Temp")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1")
    monkeypatch.setenv("UNRELATED_PRIVATE_VALUE", "private")
    assert runner.run_once(store)["id"] == job["id"]
    assert captured["creationflags"] == 512
    assert "start_new_session" not in captured
    assert captured["env"]["SYSTEMROOT"] == r"C:\Windows"
    assert captured["env"]["TEMP"] == r"C:\Temp"
    assert captured["env"]["CUDA_VISIBLE_DEVICES"] == "1"
    assert "UNRELATED_PRIVATE_VALUE" not in captured["env"]


def test_reconcile_keeps_inaccessible_process_running(tmp_path, monkeypatch):
    store = Store(tmp_path)
    submitted = store.call("worker_probe", {"worker_id": "local"})
    assert runner.claim(store)["id"] == submitted["id"]
    with store.db(True) as db:
        db.execute("UPDATE jobs SET pid=? WHERE id=?", (12345, submitted["id"]))
    monkeypatch.setattr(
        runner.psutil, "Process", lambda _: (_ for _ in ()).throw(psutil.AccessDenied())
    )
    runner.reconcile(store, startup=True)
    job = store.job(submitted["id"])
    assert job["status"] == "running"
    assert "Unable to stop interrupted process" in job["message"]
