"""A constrained read-only agent loop using an explicitly bound inference endpoint.

The only tools inspect an in-memory immutable fixture. Model responses are data;
there is no shell, filesystem write, external network or code execution tool.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request


def run(
    endpoint: str, token: str, case: dict, *, max_turns: int = 3, timeout: int = 120
) -> dict:
    fixture = case.get("files", {})
    if not isinstance(fixture, dict) or any(
        not isinstance(k, str)
        or not isinstance(v, str)
        or k.startswith("/")
        or ".." in k.split("/")
        for k, v in fixture.items()
    ):
        raise ValueError("Fixture files must map safe relative paths to text")
    if not 1 <= max_turns <= 10:
        raise ValueError("Agent max_turns must be between 1 and 10")
    history = []
    trace = []
    for turn in range(max_turns):
        instruction = (
            "You are solving a task. Return one JSON object with either "
            '{"final":"answer"}, {"tool":"list_files"}, or '
            '{"tool":"read_file","path":"relative/path"}. '
            "Only the listed read-only tools are available.\nTask: " + case["prompt"]
        )
        prompt = (
            instruction + "\nPrevious turns: " + json.dumps(history, ensure_ascii=False)
        )
        request = urllib.request.Request(
            endpoint + "/generate",
            data=json.dumps(
                {"prompt": prompt, "max_new_tokens": case.get("max_new_tokens", 64)}
            ).encode(),
            headers={
                "Authorization": "Bearer " + token,
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                generated = json.load(response)
        except (OSError, ValueError, urllib.error.HTTPError) as exc:
            raise RuntimeError(f"Agent inference endpoint failed: {exc}") from exc
        raw = generated.get("text", "")
        trace.append(
            {
                "turn": turn,
                "event": "generation",
                "output": raw,
                "active_adapter": generated.get("active_adapter"),
            }
        )
        try:
            step = json.loads(raw)
        except (TypeError, ValueError):
            return {
                "status": "invalid",
                "output": raw,
                "trace": trace,
                "reason": "Model did not return a JSON action",
            }
        if not isinstance(step, dict):
            return {
                "status": "invalid",
                "output": raw,
                "trace": trace,
                "reason": "Model action must be an object",
            }
        if isinstance(step.get("final"), str):
            return {"status": "succeeded", "output": step["final"], "trace": trace}
        tool = step.get("tool")
        if tool == "list_files":
            result = sorted(fixture)
        elif tool == "read_file" and isinstance(step.get("path"), str):
            result = fixture.get(step["path"], "File not found")
        else:
            result = "Unknown or invalid tool"
        trace.append(
            {
                "turn": turn,
                "event": "tool",
                "tool": tool,
                "path": step.get("path"),
                "result": result,
            }
        )
        history.append({"action": step, "result": result})
    return {
        "status": "invalid",
        "output": "",
        "trace": trace,
        "reason": "Agent exceeded its turn budget",
    }
