from fastapi.testclient import TestClient

from lorafactory.main import create_app
from lorafactory.store import Store
from lorafactory.workers import poll


def test_two_workers_and_fence(tmp_path, monkeypatch):
    monkeypatch.setenv("LORAFACTORY_WORKERS", '{"one":"first","two":"second"}')
    app = create_app(tmp_path / "server", False)
    s = app.state.store
    with TestClient(app) as c:
        for worker, token in [("one", "first"), ("two", "second")]:
            c.headers["Authorization"] = "Bearer " + token
            st = Store(tmp_path / worker)
            assert not poll(c, worker, st)
            j = s.call("worker_probe", {"worker_id": worker})
            assert poll(c, worker, st)
            assert s.job(j["id"])["result"]["id"] == worker
            assert (
                c.post(
                    f"/worker/{worker}/finish", json={"id": j["id"], "attempt": 1}
                ).status_code
                == 409
            )
        assert c.post("/worker/one/claim", json={}).status_code == 403
        workload = s.put(
            "benchmark_workload", {"cases": [{"id": "a", "expected": "OK"}]}
        )
        trial = s.put(
            "benchmark_result",
            {
                "workload_id": workload["id"],
                "results": [{"case_id": "a", "output": "OK"}],
            },
        )
        p = {"worker_id": "two", "trial_id": trial["id"]}
        review = s.call("worker_score_preview", p)
        assert review["outbound"]["inputs"]["cases"] == workload["cases"]
        job = s.call("worker_score", dict(p, digest=review["digest"]))
        assert poll(c, "two", st)
        assert s.job(job["id"])["result"]["task_success"] == 1
