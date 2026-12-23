import pytest

from lorafactory.benchmark import preview_experiment
from lorafactory.catalog import Catalog
from lorafactory.store import Store


def test_paired_include_exclude():
    spec = {
        "bases": [{"id": "a"}, {"id": "b"}],
        "engines": [{"id": "x"}, {"id": "y"}],
        "workloads": [{"id": "w"}],
        "combination": "paired",
    }
    assert preview_experiment(spec)["counts"]["conditions"] == 2
    spec["exclude"] = [{"bases": "a"}]
    assert preview_experiment(spec)["counts"]["conditions"] == 1
    spec["engines"].append({"id": "z"})
    with pytest.raises(ValueError):
        preview_experiment(spec)


def test_batch_control(tmp_path):
    s = Store(tmp_path)
    file = s.imports / "fixture"
    file.write_text("local")
    base = Catalog(s).import_local(str(file), "model")
    w = s.call(
        "benchmark_workload_create",
        {"name": "fixture", "cases": [{"id": "c", "prompt": "a", "expected": "b"}]},
    )
    selection = {
        "bases": [base["id"]],
        "engines": ["transformers-local"],
        "workloads": [w["id"]],
        "repetitions": 2,
    }
    exp = s.call("benchmark_freeze", selection)
    p = {"id": exp["id"]}
    assert s.call("benchmark_launch", p) == s.call("benchmark_launch", p)
    assert len(s.jobs()) == 2
    for action in ("pause", "resume", "cancel", "retry"):
        assert s.call("experiment_control", dict(p, action=action))["changed"] == 2
    assert (
        s.call("experiment_control", dict(p, action="clone"))["selection"] == selection
    )
