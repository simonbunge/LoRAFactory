"""Preview the exact loss mask used by the bundled causal language trainer."""

import json
import os
import subprocess
import sys

from .factory import _resolve

ACTIONS = {"data_tokens": "read"}


def tokenize(tokenizer, row, max_length):
    prefix = tokenizer.encode(row["prompt"], add_special_tokens=False)
    completion = tokenizer.encode(row["completion"], add_special_tokens=False)
    if tokenizer.eos_token_id is None:
        raise ValueError("The selected tokenizer has no EOS token")
    completion.append(tokenizer.eos_token_id)
    return prefix + completion, [-100] * len(prefix) + completion


def handle(store, action, p):
    data = store.get(p["data_id"], "prepared_data")
    _, base = _resolve(store, p["base_id"])
    index = int(p.get("index", 0))
    if not 0 <= index < len(data["train"]):
        raise ValueError("Select an available training example")
    # Tokenization uses the ML subprocess so the core service has no Torch dependency.
    proc = subprocess.run(
        [sys.executable, "-m", "lorafactory.data"],
        input=json.dumps(
            {
                "base": str(base),
                "row": data["train"][index],
                "max_length": int(p.get("max_length", 64)),
            }
        ),
        text=True,
        capture_output=True,
        timeout=90,
        env={k: v for k, v in os.environ.items() if k in ("HOME", "PATH", "TMPDIR")}
        | {"HF_HUB_OFFLINE": "1", "HF_HOME": str(store.root / "hub")},
    )
    if proc.returncode:
        raise ValueError(
            proc.stderr.strip().splitlines()[-1]
            if proc.stderr
            else "Tokenizer failed. Check the ML environment."
        )
    return json.loads(proc.stdout)


if __name__ == "__main__":
    from transformers import AutoTokenizer

    p = json.load(sys.stdin)
    tokenizer = AutoTokenizer.from_pretrained(p["base"], local_files_only=True)
    ids, labels = tokenize(tokenizer, p["row"], p["max_length"])
    tokens = [
        dict(
            id=t,
            text=tokenizer.convert_ids_to_tokens(t),
            loss=i > 0 and labels[i] != -100 and i < p["max_length"],
            truncated=i >= p["max_length"],
        )
        for i, t in enumerate(ids)
    ]
    print(
        json.dumps(
            dict(
                tokens=tokens,
                supervised=sum(x["loss"] for x in tokens),
                template="Prepared prompt, completion, EOS",
            )
        )
    )
