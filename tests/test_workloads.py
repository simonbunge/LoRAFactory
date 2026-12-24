"""Workload versions stay immutable across curation and frozen experiments."""

import pytest

from lorafactory import benchmark, workloads
from lorafactory.catalog import Catalog
from lorafactory.experiments import launch
from lorafactory.store import Conflict, Store


def draft(name="Fixture", cases=None, **values):
    return {
        "name": name,
        "mode": "custom_prompt",
        "cases": cases
        or [{"id": "one", "prompt": "Question", "expected": "yes", "tags": ["easy"]}],
        "tags": ["support", "Support", "held-out"],
        **values,
    }


def save(store, params):
    preview = workloads.handle(store, "workload_preview", params)
    result = workloads.handle(
        store, "workload_save", {**params, "digest": preview["digest"]}
    )
    return preview, result


def test_version_archive_and_restore_keep_frozen_cases(tmp_path):
    store = Store(tmp_path)
    before = store.list()
    first = draft()
    preview = workloads.handle(store, "workload_preview", first)
    assert preview["plan"]["measured"] == 1
    assert store.list() == before and not store.jobs()
    _, v1 = save(store, first)
    assert v1["version"] == 1 and v1["tags"] == ["support", "held-out"]
    exp = benchmark.handle(
        store,
        "benchmark_workload_create",
        {
            "name": "Legacy",
            "cases": [{"id": "old", "prompt": "old", "expected": "old"}],
        },
    )
    params = draft(
        "Revised",
        id=v1["id"],
        cases=[
            {"id": "warm", "prompt": "warm", "expected": "yes", "phase": "warmup"},
            {"id": "one", "prompt": "Revised", "expected": 42, "max_new_tokens": 3},
        ],
    )
    reviewed, v2 = save(store, params)
    assert reviewed["plan"]["warmup"] == reviewed["plan"]["measured"] == 1
    assert v2["version"] == 2 and v2["parent_id"] == v1["id"]
    assert store.get(v1["id"], "benchmark_workload") == v1
    assert v2["cases"][1]["expected"] == 42 and v2["cases"][1]["max_new_tokens"] == 3
    rows = workloads.handle(store, "workload_list", {})["items"]
    current = next(row for row in rows if row["head_id"] == v2["id"])
    assert current["version_count"] == 2
    assert any(row["head_id"] == exp["id"] for row in rows)
    history = workloads.handle(store, "workload_history", {"id": v1["id"]})
    assert [x["id"] for x in history["versions"]] == [v2["id"], v1["id"]]
    archived = workloads.handle(store, "workload_archive", {"id": current["series_id"]})
    assert archived["archived"]
    assert store.get(v1["id"], "benchmark_workload") == v1
    with pytest.raises(Conflict, match="active"):
        workloads.handle(store, "workload_preview", params)
    restored = workloads.handle(store, "workload_restore", {"id": v2["id"]})
    assert not restored["archived"]
    assert store.get(v2["id"], "benchmark_workload") == v2


def test_preview_fences_concurrent_edits_and_validates_cases(tmp_path):
    store = Store(tmp_path)
    _, first = save(store, draft())
    candidate = draft("Second", id=first["id"])
    preview = workloads.handle(store, "workload_preview", candidate)
    with pytest.raises(Conflict, match="changed"):
        workloads.handle(
            store,
            "workload_save",
            {**candidate, "name": "Changed", "digest": preview["digest"]},
        )
    workloads.handle(store, "workload_save", {**candidate, "digest": preview["digest"]})
    with pytest.raises(Conflict, match="current"):
        workloads.handle(
            store, "workload_save", {**candidate, "digest": preview["digest"]}
        )
    with pytest.raises(ValueError, match="Duplicate"):
        workloads.handle(
            store,
            "workload_preview",
            draft(
                cases=[
                    {"id": "same", "prompt": "a", "expected": "a"},
                    {"id": "same", "prompt": "b", "expected": "b"},
                ]
            ),
        )
    with pytest.raises(ValueError, match="Warm-up"):
        workloads.handle(
            store,
            "workload_preview",
            draft(
                cases=[
                    {"id": "m", "prompt": "a", "expected": "a"},
                    {"id": "w", "prompt": "b", "expected": "b", "phase": "warmup"},
                ]
            ),
        )
    with pytest.raises(ValueError, match="tags"):
        workloads.handle(store, "workload_preview", draft(tags="not a list"))
    with pytest.raises(ValueError, match="max_new_tokens"):
        workloads.handle(
            store,
            "workload_preview",
            draft(
                cases=[{"id": "m", "prompt": "a", "expected": "a", "max_new_tokens": 0}]
            ),
        )


def test_legacy_multiple_choice_edit_and_export_retain_provenance(tmp_path):
    store = Store(tmp_path)
    legacy = benchmark.handle(
        store,
        "benchmark_multiple_choice_import",
        {
            "name": "Exam",
            "release": "revision-1",
            "split": "heldout",
            "cases": [
                {
                    "id": "q1",
                    "question": "Question?",
                    "choices": ["yes", "no"],
                    "answer": 0,
                }
            ],
        },
    )
    export = workloads.handle(store, "workload_export", {"id": legacy["id"]})
    assert (
        export["format"] == "lorafactory.workload"
        and export["cases"] == legacy["cases"]
    )
    assert export["source"]["release"] == "revision-1"
    assert export["source"]["split"] == "heldout"
    _, revised = save(
        store,
        {
            "id": legacy["id"],
            "name": legacy["name"],
            "cases": legacy["cases"],
            "mode": legacy["mode"],
        },
    )
    assert revised["parent_id"] == legacy["id"] and revised["version"] == 2
    assert store.get(legacy["id"])["release"] == "revision-1"
    assert (
        len(
            workloads.handle(store, "workload_history", {"id": revised["id"]})[
                "versions"
            ]
        )
        == 2
    )
    _, clone = save(store, {k: export[k] for k in ("name", "cases", "mode", "tags")})
    assert (
        clone["series_id"] != revised["series_id"] and clone["cases"] == legacy["cases"]
    )
    _, imported = save(
        store,
        {
            **{k: export[k] for k in ("name", "cases", "mode", "tags")},
            "provenance": export["source"],
        },
    )
    assert imported["provenance"]["release"] == "revision-1"
    assert (
        workloads.handle(store, "workload_export", {"id": imported["id"]})["source"][
            "provenance"
        ]["split"]
        == "heldout"
    )


def test_frozen_experiment_uses_original_version_after_edit_and_archive(tmp_path):
    store = Store(tmp_path)
    source = store.imports / "model"
    source.write_text("small local model fixture")
    base = Catalog(store).import_local(str(source), "model")
    _, original = save(store, draft())
    selection = {
        "bases": [base["id"]],
        "engines": ["transformers-local"],
        "workloads": [original["id"]],
        "repetitions": 1,
    }
    experiment = benchmark.handle(store, "benchmark_freeze", selection)
    assert experiment["spec"]["workloads"][0]["digest"] == benchmark.digest(
        original["cases"]
    )
    _, revised = save(
        store,
        draft(
            id=original["id"],
            cases=[{"id": "new", "prompt": "different", "expected": "new"}],
        ),
    )
    workloads.handle(store, "workload_archive", {"id": revised["id"]})
    jobs = launch(store, experiment, 10000)["jobs"]
    assert len(jobs) == 1
    assert store.get(original["id"])["cases"] == original["cases"]
    assert store.get(experiment["id"])["spec"]["workloads"][0]["id"] == original["id"]


def test_workload_http_and_mcp_review_the_same_provenance(tmp_path):
    from fastapi.testclient import TestClient

    from lorafactory.main import create_app

    app = create_app(tmp_path, False, "test-token", ["read", "write"])
    payload = draft(provenance={"id": "original", "release": "r1"})
    with TestClient(app, base_url="http://localhost:8790") as client:
        client.get("/").raise_for_status()
        http = client.post("/api/workload_preview", json=payload)
        assert http.is_success, http.text
        response = client.post(
            "/mcp",
            headers={
                "Authorization": "Bearer test-token",
                "Accept": "application/json, text/event-stream",
            },
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "workload_preview",
                    "arguments": {"params": payload},
                },
            },
        )
        result = response.json()["result"]
        assert not result["isError"], result
        assert result["structuredContent"] == http.json()
        save_response = client.post(
            "/api/workload_save", json={**payload, "digest": http.json()["digest"]}
        )
        assert save_response.is_success, save_response.text
        assert save_response.json()["provenance"]["release"] == "r1"
