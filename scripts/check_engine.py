"""Exercise an installed engine with an existing, small local model and optional adapter.

Use only in a disposable LoRAFactory workspace. The script creates catalogue
copies and benchmark records. It removes its own server profile on completion.
"""

import argparse
import json
import socket
import time
import uuid
from pathlib import Path

if __package__:
    from ._fixture_approvals import review_store_outputs
else:
    from _fixture_approvals import review_store_outputs

from lorafactory.catalog import Catalog
from lorafactory.main import owner
from lorafactory.runner import run_once
from lorafactory.store import Store


def free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def run_job(store, job_id):
    job = run_once(store)
    if not job or job["id"] != job_id or job["status"] != "succeeded":
        raise RuntimeError(f"Job {job_id} failed: {job and job.get('error')}")
    return job["result"]


def run(args):
    root = Path(args.data_dir).expanduser().resolve()
    if not (root / "factory.sqlite3").is_file():
        raise ValueError(
            "Select the disposable workspace containing the engine installation"
        )
    model_path = Path(args.model_path).expanduser().resolve(strict=True)
    adapter_path = (
        Path(args.adapter).expanduser().resolve(strict=True) if args.adapter else None
    )
    store = Store(root)
    server_id = None
    with owner(store):
        if any(
            job["status"] in ("queued", "blocked", "running", "paused")
            for job in store.jobs()
        ):
            raise ValueError("Workspace has unfinished jobs. Use a clean workspace.")
        catalogue = Catalog(store)
        model = catalogue.import_local(
            str(model_path), "model", name="Engine check model"
        )
        adapter = (
            catalogue.import_local(
                str(adapter_path), "adapter", name="Engine check adapter"
            )
            if adapter_path
            else None
        )
        if adapter:
            adapter = store.call(
                "catalog_bind_base", {"id": adapter["id"], "base_id": model["id"]}
            )["asset"]
        params = dict(
            name="Engine check " + uuid.uuid4().hex[:12],
            installation_id=args.installation_id,
            model_id=model["id"],
            adapter_id=adapter["id"] if adapter else None,
            port=args.port if args.port is not None else free_port(),
        )
        if args.template is not None:
            params["template"] = args.template
        preview = store.call("engine_preview", params)
        try:
            server = store.call("engine_save", {**params, "digest": preview["digest"]})
            server_id = server["id"]
            store.call(
                "engine_start", {"id": server_id, "digest": server["plan_digest"]}
            )
            deadline = time.monotonic() + args.start_timeout
            while True:
                server = store.get(server_id, "engine_server")
                if server["status"] == "running":
                    break
                if server["status"] == "failed":
                    logs = store.call("engine_logs", {"id": server_id})
                    raise RuntimeError(
                        f"Engine failed to start: {logs['text'][-1500:]}"
                    )
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        "Engine did not become ready before the deadline"
                    )
                time.sleep(0.5)

            engine_id = "server:" + server_id
            workload = store.call(
                "benchmark_workload_create",
                {
                    "name": "Engine check",
                    "cases": [
                        {
                            "id": "one",
                            "prompt": "hello",
                            "expected": "yes",
                            "max_new_tokens": 3,
                        }
                    ],
                },
            )
            spec = {
                "bases": [model["id"]],
                "engines": [engine_id],
                "workloads": [workload["id"]],
                "adapters": [adapter["id"]] if adapter else [],
            }
            if adapter:
                before = store.call("benchmark_preview", spec)
                assert before["counts"]["excluded_cells"] == 1, before["cells"]
                probe = store.call(
                    "benchmark_probe",
                    {
                        "base_id": model["id"],
                        "adapter_id": adapter["id"],
                        "engine_id": engine_id,
                    },
                )
                observation = run_job(store, probe["id"])
                if not observation.get("passed"):
                    raise ValueError("Engine adapter activation probe did not pass")
            preview = store.call("benchmark_preview", spec)
            expected = 2 if adapter else 1
            if (
                preview["counts"]["trials"] != expected
                or preview["counts"]["excluded_cells"] != 0
                or preview["counts"]["matched_pairs"] != (1 if adapter else 0)
            ):
                raise ValueError(
                    f"Unexpected benchmark eligibility: {preview['cells']}"
                )
            experiment = store.call(
                "benchmark_freeze",
                {**spec, "expected_manifest_hash": preview["manifest_hash"]},
            )
            submitted = store.call("benchmark_launch", {"id": experiment["id"]})
            if submitted["count"] != expected:
                raise ValueError("Unexpected queued trial count")
            for job_id in submitted["jobs"]:
                run_job(store, job_id)
            review_store_outputs(store, submitted["jobs"], "benchmark", expected)
            report = store.call("benchmark_comparison", {"id": experiment["id"]})
            trials = [
                row
                for row in store.list("benchmark_result")
                if row["experiment_id"] == experiment["id"]
            ]
            if (
                len(report["facts"]) != expected
                or report["comparison"]["count"] != (1 if adapter else 0)
                or len(trials) != expected
                or any(
                    len(row["results"]) != 1
                    or row["results"][0]["status"] != "succeeded"
                    or type(row["results"][0].get("output_tokens")) is not int
                    for row in trials
                )
            ):
                raise ValueError(
                    "Engine trials did not produce complete measured results"
                )
            summary = {
                "status": "succeeded",
                "engine": preview["resolved"]["engines"][0]["binding"]["engine"],
                "tag": preview["resolved"]["engines"][0]["binding"]["tag"],
                "adapter_probe": "passed" if adapter else "not requested",
                "trials": len(trials),
                "matched_pairs": report["comparison"]["count"],
                "token_counts": [row["results"][0]["output_tokens"] for row in trials],
            }
        finally:
            if server_id:
                try:
                    store.call("engine_stop", {"id": server_id})
                finally:
                    store.call("engine_delete", {"id": server_id})
    print(json.dumps(summary))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "data_dir", help="Disposable workspace with an installed engine"
    )
    parser.add_argument("installation_id", help="Verified engine installation ID")
    parser.add_argument("model_path", help="Local model file or directory")
    parser.add_argument("--adapter", help="Local adapter file or directory")
    parser.add_argument(
        "--port", type=int, help="Loopback port; defaults to a free port"
    )
    parser.add_argument("--template", help="Reviewed launch template for this test")
    parser.add_argument("--start-timeout", type=int, default=180)
    args = parser.parse_args()
    if args.start_timeout < 1:
        parser.error("--start-timeout must be positive")
    run(args)


if __name__ == "__main__":
    main()
