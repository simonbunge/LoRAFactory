import math

from lorafactory import analysis


class MemoryStore:
    def __init__(self, trials, scores):
        self.trials, self.scores = trials, scores

    def list(self, kind):
        return (
            self.trials
            if kind == "benchmark_result"
            else self.scores
            if kind == "benchmark_score_pass"
            else []
        )


def fact(trial, adapter, rep, passed, expected, **extra):
    return {
        "trial_id": trial,
        "adapter": adapter,
        "condition_id": "target-condition",
        "repetition": rep,
        "seed": rep,
        "metric_revision": 1,
        "direction": "higher",
        "passed": passed,
        "expected": expected,
        "value": passed / expected,
        "eligible": True,
        "training_datasets": [],
        **extra,
    }


def test_weighted_aggregation_membership_and_raw_percentiles(monkeypatch):
    facts = [
        fact("a", "adapt", 0, 1, 1, training_overlap="unknown"),
        fact("b", "adapt", 1, 0, 9, training_overlap="unknown"),
    ]
    for f in facts:
        f["training_datasets"] = ["d1", "d2"]
    trials = [
        {
            "id": "a",
            "results": [
                {"elapsed_seconds": 0.001},
                {"phase": "warmup", "elapsed_seconds": 5},
            ],
        },
        {"id": "b", "results": [{"elapsed_seconds": 0.003}]},
    ]
    store = MemoryStore(trials, [])
    monkeypatch.setattr(analysis, "comparison", lambda *args: {"facts": facts})
    result = analysis.analyze(
        store, {"experiment_id": "e", "filters": {"training_datasets": ["d1", "d2"]}}
    )
    group = result["groups"][0]
    assert len(result["facts"]) == 2
    assert group["task_success"] == 0.1
    assert group["latency_ms"]["count"] == 2
    assert math.isclose(group["latency_ms"]["median"], 2)
    assert math.isclose(group["latency_ms"]["p95"], 2.9)
    assert analysis.uncertainty([1])["low"] is None


def test_pair_matching_case_outcomes_and_direct_gap(monkeypatch):
    facts = [
        fact("base", None, 0, 1, 2),
        fact("direct", "d", 0, 2, 2, production_method="direct_sft"),
        fact("transfer", "t", 0, 1, 2, production_method="cross_lora"),
    ]
    monkeypatch.setattr(analysis, "comparison", lambda *args: {"facts": facts})
    trials = [{"id": key, "results": []} for key in ("base", "direct", "transfer")]
    scores = [
        {
            "trial_id": "base",
            "primary": True,
            "score": {
                "cases": [
                    {"case_id": "one", "passed": False},
                    {"case_id": "two", "passed": True},
                ]
            },
        },
        {
            "trial_id": "direct",
            "primary": True,
            "score": {
                "cases": [
                    {"case_id": "one", "passed": True},
                    {"case_id": "two", "passed": True},
                ]
            },
        },
        {
            "trial_id": "transfer",
            "primary": True,
            "score": {
                "cases": [
                    {"case_id": "one", "passed": True},
                    {"case_id": "two", "passed": False},
                ]
            },
        },
    ]
    result = analysis.analyze(
        MemoryStore(trials, scores),
        {
            "experiment_id": "e",
            "baseline": None,
            "direct_adapter": "d",
            "filters": {"adapter": ["t"]},
        },
    )
    assert result["paired"]["pairs"][0]["control_trial_id"] == "base"
    assert result["direct_sft_gap"]["pairs"][0]["delta"] == -0.5
    assert {r["outcome"] for r in result["case_differences"]["pairs"]} == {
        "fixed",
        "regressed",
    }
    assert result["case_differences"]["uncertainty_by_group"][0]["n"] == 2
