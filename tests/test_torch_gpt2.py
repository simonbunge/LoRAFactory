"""Real inference equivalence and adapter switching on small local fixtures."""

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from lorafactory.ml_cli import fixture, infer, train
from lorafactory.torch_gpt2 import GPT2TorchEngine


def test_functional_engine_matches_transformers_and_isolates_adapters(tmp_path):
    import numpy as np

    base = tmp_path / "base"
    fixture(base)
    adapters = []
    for index, answer in enumerate(("yes", "no")):
        path = tmp_path / f"adapter-{index}"
        train(
            {
                "base": str(base),
                "output": str(path),
                "rows": [{"prompt": "question", "completion": answer}],
                "preset": {
                    "steps": 1,
                    "rank": 2,
                    "alpha": 4,
                    "target_modules": ["c_attn"],
                },
            }
        )
        adapters.append(path)
    engine = GPT2TorchEngine(base)
    prompt = "hello world question"
    # Repeated prefix and switching in one engine instance must reproduce
    # separately loaded Transformer references, including the bare base.
    previous = {}
    for adapter in (None, adapters[0], adapters[1], adapters[0], None):
        actual = engine.infer(prompt, adapter, 3)
        reference = infer(str(base), prompt, str(adapter) if adapter else None, 3)
        np.testing.assert_allclose(
            actual["logits"], reference["logits"], atol=2e-6, rtol=2e-5
        )
        assert actual["output_ids"] == reference["output_ids"]
        key = str(adapter)
        if key in previous:
            np.testing.assert_array_equal(actual["logits"], previous[key])
        previous[key] = actual["logits"]
    assert not np.allclose(
        previous[str(adapters[0])], previous[str(adapters[1])], atol=1e-8
    )
    from concurrent.futures import ThreadPoolExecutor

    requested = [None, adapters[0], adapters[1], adapters[0], None, adapters[1]]
    with ThreadPoolExecutor(max_workers=3) as executor:
        concurrent = list(
            executor.map(lambda adapter: engine.infer(prompt, adapter, 1), requested)
        )
    for adapter, result in zip(requested, concurrent):
        np.testing.assert_allclose(
            result["logits"], previous[str(adapter)], atol=1e-7, rtol=1e-6
        )
