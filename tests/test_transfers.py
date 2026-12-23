import multiprocessing as mp
import os
from lorafactory.runner import claim
from lorafactory.store import Store


def simulate(root, job, barrier, report):
    from lorafactory import catalog
    import huggingface_hub

    files = [
        {"path": "config.json", "size": 2, "blob_id": "one"},
        {"path": "weights", "size": 4, "blob_id": "two"},
    ]
    catalog._hub_preview = lambda store, p: {"files": files}

    def download(**kwargs):
        barrier.wait(10)
        report.put((job["id"], os.getenv("HF_XET_HIGH_PERFORMANCE")))
        destination = kwargs["local_dir"]
        destination.mkdir()
        (destination / "config.json").write_text("{}")

    huggingface_hub.snapshot_download = download
    result = catalog.execute(
        Store(root),
        "hub_download",
        dict(
            job["payload"],
            repo_id="example/name",
            repo_type="model",
            revision="a" * 40,
            kind="model",
            files=files[:1],
        ),
        job["id"],
    )
    assert result["asset"]["replica"]["status"] == "partial"


def test_simultaneous_transfers(tmp_path):
    s = Store(tmp_path)
    for flag in (True, False, True):
        s.enqueue("hub_download", {"high_performance": flag})
    jobs = [claim(s), claim(s)]
    assert not claim(s)
    ctx = mp.get_context("spawn")
    barrier = ctx.Barrier(2)
    report = ctx.Queue()
    procs = [
        ctx.Process(target=simulate, args=(tmp_path, job, barrier, report))
        for job in jobs
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(20)
        assert p.exitcode == 0
    assert dict(report.get(timeout=3) for _ in procs) == {
        jobs[0]["id"]: "1",
        jobs[1]["id"]: None,
    }
