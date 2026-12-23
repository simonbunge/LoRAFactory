"""Repeated-prefix adapter-switch and separate-process concurrency probe."""

import argparse
import concurrent.futures
import json
import subprocess
import sys
from pathlib import Path


def isolated(base, adapter, prompt):
    command = [
        sys.executable,
        "-m",
        "lorafactory.torch_gpt2",
        "--base",
        base,
        "--prompt",
        prompt,
        "--max-new-tokens",
        "1",
    ]
    if adapter:
        command += ["--adapter", adapter]
    result = subprocess.run(command, text=True, capture_output=True, timeout=120)
    if result.returncode:
        raise RuntimeError("Isolated reference failed: " + result.stderr[-1500:])
    return json.loads(result.stdout)


def difference(reference, actual, tolerance):
    if len(reference["logits"]) != len(actual["logits"]):
        return {"passed": False, "reason": "Logit shapes differ"}
    error = max(
        (abs(a - b) for a, b in zip(reference["logits"], actual["logits"])), default=0
    )
    tokens_equal = reference["output_ids"] == actual["output_ids"]
    return {
        "passed": bool(error <= tolerance and tokens_equal),
        "max_absolute_logit_error": error,
        "tokens_equal": tokens_equal,
        "reference_output_ids": reference["output_ids"],
        "actual_output_ids": actual["output_ids"],
    }


def run(base, adapter_a, adapter_b, prompt, tolerance=1e-5):
    if Path(adapter_a).resolve() == Path(adapter_b).resolve():
        raise ValueError("Choose two distinct adapter builds")
    if not 0 < tolerance <= 1e-3:
        raise ValueError("Tolerance must be positive and no greater than 0.001")
    refs = {
        label: isolated(base, path, prompt)
        for label, path in [("base", None), ("a", adapter_a), ("b", adapter_b)]
    }
    from .torch_gpt2 import GPT2TorchEngine

    engine = GPT2TorchEngine(base)
    sequence = [
        ("base", None),
        ("a", adapter_a),
        ("b", adapter_b),
        ("a", adapter_a),
        ("base", None),
    ]
    switching = []
    for index, (label, path) in enumerate(sequence):
        row = difference(refs[label], engine.infer(prompt, path, 1), tolerance)
        switching.append({"step": index, "adapter": label, **row})
    # Launch two independent local sessions concurrently against the same base.
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = {
            label: pool.submit(isolated, base, path, prompt)
            for label, path in [("a", adapter_a), ("b", adapter_b)]
        }
        concurrent_results = [
            {"adapter": label, **difference(refs[label], future.result(), tolerance)}
            for label, future in futures.items()
        ]
    return {
        "passed": all(row["passed"] for row in switching + concurrent_results),
        "tolerance": tolerance,
        "protocol": "base,A,B,A,base repeated prefix with isolated references and concurrent independent processes",
        "switching": switching,
        "concurrent": concurrent_results,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True)
    parser.add_argument("--adapter-a", required=True)
    parser.add_argument("--adapter-b", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    args = parser.parse_args()
    print(
        json.dumps(
            run(args.base, args.adapter_a, args.adapter_b, args.prompt, args.tolerance),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
