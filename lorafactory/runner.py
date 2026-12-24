"""Exclusive local compute and two isolated transfer slots."""

import os
import signal
import subprocess
import sys
import threading
import time
import traceback

import psutil

from . import access, retirement
from .store import PauseJob, Store, encode, handler, local, redact, unpack

_WINDOWS = sys.platform == "win32"


def claim(store, worker="local", capacity=None, allowed=None, only_id=None):
    with store.db(True) as db:
        active = [
            r[0]
            for r in db.execute(
                "SELECT action FROM jobs WHERE worker=? AND status='running'", (worker,)
            )
        ]
        transfers = active.count("hub_download")
        if worker != "local" and active:
            return
        for row in db.execute(
            "SELECT * FROM jobs WHERE worker=? AND status IN ('queued','blocked') ORDER BY created",
            (worker,),
        ).fetchall():
            job = unpack(row)
            if only_id and job["id"] != only_id:
                continue
            retired = retirement.queued_reason(db, job)
            if retired:
                retirement.cancel(store, db, job["id"], retired)
                continue
            if job["action"] == "hub_download":
                if transfers >= 2:
                    continue
            elif len(active) > transfers:
                continue
            if allowed is not None and job["action"] not in allowed:
                continue
            denied = (
                access.local_claim_denial(db, job["actor"])
                if worker == "local"
                else None
            )
            if denied:
                db.execute(
                    "UPDATE jobs SET status='cancelled',message=?,updated=? WHERE id=?",
                    (denied, time.time(), job["id"]),
                )
                store.event(db, job["id"], denied)
                continue
            reason = ""
            for dep in job["dependencies"]:
                status = db.execute(
                    "SELECT status FROM jobs WHERE id=?", (dep,)
                ).fetchone()[0]
                if status != "succeeded":
                    reason = f"Dependency {dep} is {status}"
                    break
            for key, n in (
                job["payload"].get("resources", {}).items()
                if isinstance(job["payload"].get("resources"), dict)
                else []
            ):
                if (
                    key in ("cpu", "ram", "disk", "gpu")
                    and isinstance(n, (int, float))
                    and n > (capacity or {}).get(key, 0)
                ):
                    reason = f"Insufficient {key} on {worker}"
            if reason:
                if job["message"] != reason:
                    db.execute(
                        "UPDATE jobs SET status='blocked',message=?,updated=? WHERE id=?",
                        (reason, time.time(), job["id"]),
                    )
                    store.event(db, job["id"], reason)
                continue
            now = time.time()
            db.execute(
                "UPDATE jobs SET status='running',attempt=attempt+1,progress=0,message='Running',updated=?,lease=?,error=NULL,pid=NULL WHERE id=?",
                (now, now + 60, job["id"]),
            )
            db.execute(
                "INSERT INTO attempts VALUES(?,?,?,?,NULL,'running',NULL)",
                (job["id"], job["attempt"] + 1, worker, now),
            )
            store.event(db, job["id"], f"Attempt {job['attempt'] + 1} on {worker}")
            return unpack(
                db.execute("SELECT * FROM jobs WHERE id=?", (job["id"],)).fetchone()
            )


def finish(store, job, status, result=None, error=None, commit=None):
    with store.db(True) as db:
        now = time.time()
        msg = redact(error or status)
        params = (job["id"], job["attempt"], job["worker"])
        if not db.execute(
            "SELECT 1 FROM jobs WHERE id=? AND attempt=? AND worker=? AND status='running'",
            params,
        ).fetchone():
            return False
        if job["worker"] != "local":
            lease = db.execute(
                "SELECT lease FROM jobs WHERE id=?", (job["id"],)
            ).fetchone()[0]
            if (status == "lost" and lease > now) or (
                status != "lost" and lease <= now
            ):
                return False
        db.execute(
            "UPDATE attempts SET status=?,finished=?,error=? WHERE job_id=? AND attempt=?",
            (status, now, msg if error else None, *params[:2]),
        )
        db.execute(
            "UPDATE jobs SET status=?,result=?,message=?,error=?,progress=?,lease=NULL,pid=NULL,updated=? WHERE id=?",
            (
                "failed" if status == "lost" else status,
                encode(result),
                msg,
                msg if error else None,
                1 if status == "succeeded" else job["progress"],
                now,
                job["id"],
            ),
        )
        from .experiments import update_batch

        owner = db.execute(
            "SELECT user_id FROM job_owners WHERE job_id=?", (job["id"],)
        ).fetchone()
        user_id = owner[0] if owner else None
        if commit:
            commit(db, user_id)
        if status == "succeeded" and job["worker"] == "local":
            from .release_gate import finish as review_outputs

            review_outputs(db, job, user_id)
        if (
            status == "succeeded"
            and user_id
            and job["action"] in ("factory_train", "trans_run", "benchmark_trial")
        ):
            from .users import credit_db, ensure

            ensure(db)
            credit_db(
                db,
                user_id,
                "benchmark" if job["action"] == "benchmark_trial" else "training",
                job["id"],
                job["worker"],
            )
        update_batch(db, job)
        store.event(db, job["id"], msg)
        return True


def stop_process_tree(proc):
    # A Windows venv interpreter or console entry point can be a launcher.
    # Its children may still own workspace locks after the launcher exits.
    processes = list(reversed(proc.children(recursive=True))) + [proc]
    for process in processes:
        try:
            process.terminate()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(processes, timeout=2)
    for process in alive:
        try:
            process.kill()
        except psutil.NoSuchProcess:
            pass
    _, alive = psutil.wait_procs(alive, timeout=2)
    if alive:
        raise RuntimeError("Unable to stop all processes in the subprocess tree")


def stop_child(child, timeout=10):
    """Stop a subprocess we started and reap it before releasing its workspace."""
    if child.poll() is None:
        if _WINDOWS:
            try:
                stop_process_tree(psutil.Process(child.pid))
            except psutil.NoSuchProcess:
                pass
        else:
            child.terminate()
    try:
        child.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait()


def _has_live_process(processes):
    # is_running() includes zombies until their parent reaps them.
    for process in processes:
        try:
            if process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
                return True
        except psutil.NoSuchProcess:
            continue
    return False


def stop_group(pid, job_id):
    """Stop a job's own process tree, never a reused or unrelated PID."""
    if not pid or not job_id:
        return
    try:
        proc = psutil.Process(pid)
        command = proc.cmdline()
        if (
            len(command) < 6
            or command[1:3] != ["-m", "lorafactory.runner"]
            or command[4] != job_id
            or not proc.is_running()
        ):
            return
        if _WINDOWS:
            stop_process_tree(proc)
        else:
            members = [proc, *proc.children(recursive=True)]
            if os.getpgid(pid) != pid:
                return
            try:
                os.killpg(pid, signal.SIGTERM)
                time.sleep(0.15)
                if _has_live_process(members):
                    os.killpg(pid, signal.SIGKILL)
            except PermissionError:
                # macOS can return EPERM if the group exited between the
                # liveness check and the signal. Preserve real denials.
                if _has_live_process(members):
                    raise
    except (psutil.NoSuchProcess, ProcessLookupError):
        pass


def reconcile(store, startup=False):
    if startup:
        retirement.cancel_pending(store)
    with store.db() as db:
        rows = db.execute(
            "SELECT * FROM jobs WHERE status='running' AND (lease<? OR (worker='local' AND ?))",
            (time.time(), startup),
        ).fetchall()
    for row in rows:
        if row["worker"] == "local" and row["pid"]:
            try:
                stop_group(row["pid"], row["id"])
            except (psutil.Error, OSError, RuntimeError):
                # Do not claim an attempt stopped if its process is inaccessible.
                with store.db(True) as db:
                    message = (
                        "Unable to stop interrupted process. Review host permissions."
                    )
                    db.execute(
                        "UPDATE jobs SET message=? WHERE id=? AND status='running'",
                        (message, row["id"]),
                    )
                    store.event(db, row["id"], message)
                continue
        finish(
            store,
            unpack(row),
            "lost",
            error="Attempt interrupted. Review retained outputs and retry frozen inputs.",
        )


def control(store, id, action):
    choices = {
        "pause": (("queued", "blocked"), "paused"),
        "resume": (("paused",), "queued"),
        "retry": (("failed", "cancelled"), "queued"),
        "cancel": (("running", "queued", "paused", "blocked"), "cancelled"),
    }
    if action not in choices:
        raise ValueError("Expected pause, resume, retry or cancel")
    allowed, status = choices[action]
    with store.db(True) as db:
        row = db.execute("SELECT * FROM jobs WHERE id=?", (id,)).fetchone()
        if row and action in ("retry", "resume"):
            retired = retirement.queued_reason(db, unpack(row))
            if retired:
                raise ValueError(retired)
        if not row or row["status"] not in allowed:
            raise ValueError(f"Job must be in {allowed} for {action}")
        if row["status"] == "running":
            db.execute(
                "UPDATE attempts SET status='cancelled',finished=? WHERE job_id=? AND attempt=?",
                (time.time(), id, row["attempt"]),
            )
            if row["worker"] == "local":
                stop_group(row["pid"], row["id"])
        db.execute(
            "UPDATE jobs SET status=?,message=?,updated=?,lease=NULL,pid=NULL,error=NULL WHERE id=?",
            (status, status, time.time(), id),
        )
        store.event(db, id, status)
    return store.job(id)


def child(store, id, attempt):
    job = store.job(id)
    store.lease = (id, attempt)
    local.actor = job["actor"]
    try:
        if job["attempt"] != attempt or job["status"] != "running":
            return
        retirement.reject(job["action"], job["payload"])
        result = handler(job["action"]).execute(
            store, job["action"], job["payload"], id
        )
        finish(store, job, "succeeded", result)
    except PauseJob as exc:
        finish(store, store.job(id), "paused", error=str(exc))
    except Exception as exc:
        traceback.print_exc()
        finish(store, store.job(id), "failed", error=str(exc) or type(exc).__name__)


def run_once(store, shutdown=None, only_id=None):
    from .system import machine

    job = claim(store, capacity=machine(store)["capacity"], only_id=only_id)
    if not job:
        return
    uid = job["id"]
    proc = None
    try:
        env = {
            k: v
            for k, v in os.environ.items()
            if k
            in (
                "PATH",
                "HOME",
                "TMPDIR",
                "LANG",
                "VIRTUAL_ENV",
                "UV_CACHE_DIR",
                "SSL_CERT_FILE",
                "CUDA_VISIBLE_DEVICES",
                "HIP_VISIBLE_DEVICES",
                "ROCR_VISIBLE_DEVICES",
            )
            or (
                _WINDOWS
                and k.upper()
                in (
                    "SYSTEMROOT",
                    "WINDIR",
                    "TEMP",
                    "TMP",
                    "USERPROFILE",
                    "COMSPEC",
                    "PATHEXT",
                )
            )
            or (
                job["action"]
                in (
                    "hub_download",
                    "publication_submit",
                    "watch_scan",
                    "benchmark_score_judge",
                )
                and k.startswith("LF_CREDENTIAL_")
            )
        }
        env.update(
            PYTHONUNBUFFERED="1",
            PYTHONUTF8="1",
            TOKENIZERS_PARALLELISM="false",
            HF_HOME=str(store.root / "hub"),
            OMP_NUM_THREADS="1",
            HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        )
        with store.db(True) as db:
            if (
                db.execute("SELECT status FROM jobs WHERE id=?", (uid,)).fetchone()[0]
                != "running"
            ):
                return
            process_group = (
                {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
                if _WINDOWS
                else {"start_new_session": True}
            )
            proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "lorafactory.runner",
                    str(store.root),
                    uid,
                    str(job["attempt"]),
                ],
                **process_group,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                encoding="utf-8",
                errors="replace",
            )
            db.execute("UPDATE jobs SET pid=? WHERE id=?", (proc.pid, uid))

        def drain():
            for line in proc.stdout:
                with store.db(True) as db:
                    store.event(db, uid, line.rstrip()[:4096])

        log = threading.Thread(target=drain, daemon=True)
        log.start()
        while proc.poll() is None:
            if shutdown and shutdown.is_set():
                stop_group(proc.pid, uid)
                proc.wait()
                break
            with store.db(True) as db:
                db.execute(
                    "UPDATE jobs SET lease=? WHERE id=? AND status='running' AND attempt=?",
                    (time.time() + 60, uid, job["attempt"]),
                )
            time.sleep(0.15)
        log.join(timeout=2)
        finish(
            store,
            store.job(uid) | {"attempt": job["attempt"]},
            "lost",
            error=f"Process exited {proc.returncode} before completion",
        )
    except Exception as exc:
        if proc and proc.poll() is None:
            stop_group(proc.pid, uid)
        finish(store, job, "failed", error=str(exc))
    return store.job(uid)


if __name__ == "__main__":
    child(Store(sys.argv[1]), sys.argv[2], int(sys.argv[3]))
