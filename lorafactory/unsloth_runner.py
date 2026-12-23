"""Isolated entry point. The selected trainer owns optimization and evaluation."""

import json
import sys
from pathlib import Path


def main():
    # -I omits the script directory. Only the packaged connector may be imported here.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    run = Path(sys.argv[1])
    config = json.loads(run.read_text())
    p = config["preset"]
    if p["trainer"] != "unsloth" or p["device"] not in ("mlx", "cuda"):
        raise ValueError("Expected a reviewed Unsloth device")
    if not Path(config["base"]).is_absolute() or not Path(config["base"]).is_dir():
        raise ValueError("Expected a pinned local model directory")
    if p["device"] == "mlx":
        from unsloth_mlx import train
    else:
        from unsloth_cuda import train
    result = train(config)
    # Stdout may also carry third-party diagnostics. Never parse that as a result.
    run.with_name("result.json").write_text(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    main()
