"""Review only known outputs created by a disposable verification workflow.

This helper is used by test scripts, never by the application. Each caller
supplies its own exact job IDs, expected output kind and expected count.
"""


def review_fixture_outputs(call, job_ids, kind, expected, expected_ids):
    if kind not in ("adapter", "benchmark") or not job_ids or expected < 1:
        raise ValueError("An explicit fixture output kind, job and count are required")
    if len(set(expected_ids)) != expected or any(not value for value in expected_ids):
        raise ValueError(
            "The submitted fixture jobs do not identify all expected outputs"
        )
    jobs = set(job_ids)
    pending, offset = [], 0
    while True:
        page = call(
            "approval_list",
            {"status": "pending", "kind": kind, "offset": offset, "limit": 500},
        )
        items = page["items"]
        pending.extend(item for item in items if item["job_id"] in jobs)
        offset += len(items)
        if offset >= page["total"]:
            break
        if not items:
            raise ValueError("Could not enumerate fixture candidates")
    if len(pending) != expected or any(item["status"] != "pending" for item in pending):
        raise ValueError(
            f"Expected {expected} pending {kind} fixture outputs for {jobs}: {pending}"
        )
    if {item["output_id"] for item in pending} != set(expected_ids):
        raise ValueError("Pending candidates differ from the submitted fixture outputs")
    outputs = []
    for item in pending:
        uid = item["output_id"]
        if uid in outputs:
            raise ValueError("Duplicate fixture candidate")
        evidence = call("approval_get", {"kind": kind, "output_id": uid})
        candidate = evidence["candidate"]
        record = evidence["evidence"]["asset" if kind == "adapter" else "trial"]
        if (
            candidate["job_id"] not in jobs
            or candidate["status"] != "pending"
            or record["id"] != uid
        ):
            raise ValueError("Fixture candidate does not match the expected job")
        normal_action = "catalog_get" if kind == "adapter" else "trial_detail"
        try:
            call(normal_action, {"id": uid})
        except (ValueError, PermissionError):
            pass
        else:
            raise ValueError("Pending fixture output is visible before approval")
        if kind == "adapter":
            visible = call("catalog_list", {"kind": "adapter", "limit": 500})["assets"]
        else:
            visible = call("records", {"kind": "benchmark_result", "limit": 500})[
                "items"
            ]
        if any(record["id"] == uid for record in visible):
            raise ValueError("Pending fixture output appears in ordinary discovery")
        outputs.append(uid)
    decision = call(
        "approval_decide",
        {
            "items": [{"kind": kind, "output_id": uid} for uid in outputs],
            "decision": "approved",
        },
    )
    if len(decision["items"]) != expected:
        raise ValueError("Fixture approval did not release every expected output")
    normal_action = "catalog_get" if kind == "adapter" else "trial_detail"
    for uid in outputs:
        result = call(normal_action, {"id": uid})
        record = result["asset" if kind == "adapter" else "trial"]
        if record["id"] != uid:
            raise ValueError("Approved fixture output could not be inspected")
    return outputs


def review_store_outputs(store, job_ids, kind, expected):
    expected_ids = []
    for job_id in job_ids:
        job = store.job(job_id)
        result = job.get("result") or {}
        if kind == "adapter" and job["action"] == "remote_execute":
            expected_ids.extend(
                item["id"]
                for item in result.get("assets", [])
                if item["kind"] == "adapter"
            )
        elif kind == "adapter":
            expected_ids.append(result.get("asset", {}).get("id"))
        elif job["action"] == "remote_execute":
            expected_ids.extend(
                item["trial_id"]
                for item in result.get("children", [])
                if item["action"] == "benchmark_trial"
            )
        else:
            expected_ids.append(job["payload"].get("trial_id"))
    return review_fixture_outputs(
        lambda action, params: store.command(action, params),
        job_ids,
        kind,
        expected,
        expected_ids,
    )
