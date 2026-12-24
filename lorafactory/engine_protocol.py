"""Loopback inference protocols. Require a response matching the requested model."""

import subprocess
from pathlib import Path

import httpx


class IdentityError(ValueError):
    """The server is ready, but it cannot confirm the reviewed model or adapter."""


def _read(response):
    if not response.is_success:
        reason = response.text[-600:]
        raise ValueError(f"Engine returned HTTP {response.status_code}. {reason}")
    try:
        return response.json()
    except ValueError as exc:
        raise ValueError("Engine returned invalid JSON") from exc


def ready(server, timeout=3):
    """Check the identity served by this process, including the requested adapter."""
    with httpx.Client(
        base_url=server["endpoint"], timeout=timeout, trust_env=False
    ) as client:
        health = client.get("/health")
        if not health.is_success:
            raise ValueError(f"Server health returned HTTP {health.status_code}")
        try:
            models = _read(client.get("/v1/models"))
        except ValueError as exc:
            raise IdentityError(str(exc)) from exc
        rows = models.get("data", []) if isinstance(models, dict) else []
        if not isinstance(rows, list) or not all(
            isinstance(row, dict) and isinstance(row.get("id"), str) for row in rows
        ):
            raise IdentityError("Malformed engine model list")
        names = {row["id"] for row in rows}
        if server["model_alias"] not in names:
            raise IdentityError("Server did not acknowledge the selected base model")
        if server["adapter_id"]:
            if server["engine"] == "llama.cpp":
                try:
                    entries = _read(client.get("/lora-adapters"))
                except ValueError as exc:
                    raise IdentityError(str(exc)) from exc
                if not (
                    isinstance(entries, list)
                    and len(entries) == 1
                    and isinstance(entries[0], dict)
                    and type(entries[0].get("id")) is int
                    and entries[0]["id"] == 0
                    and type(entries[0].get("scale")) in (int, float)
                    and entries[0].get("scale") == 1
                    and isinstance(entries[0].get("path"), str)
                    and Path(entries[0]["path"]) == Path(server["variables"]["ADAPTER"])
                ):
                    raise IdentityError(
                        "llama.cpp did not acknowledge the exact loaded GGUF adapter at scale 1"
                    )
            elif server["adapter_alias"] not in names:
                raise IdentityError(
                    "vLLM did not acknowledge the requested PEFT adapter"
                )
    return sorted(names)


def complete(binding, prompt, *, adapter_id, max_new_tokens, seed, timeout):
    """Request a specific control or adapter without changing shared engine state."""
    if adapter_id is not None and adapter_id != binding["adapter_id"]:
        raise ValueError("Requested adapter is not loaded on this server")
    if (
        not isinstance(prompt, str)
        or type(max_new_tokens) is not int
        or max_new_tokens <= 0
    ):
        raise ValueError("A text prompt and a positive token limit are required")
    llama = binding["engine"] == "llama.cpp"
    params = dict(prompt=prompt, temperature=0, seed=seed, stream=False)
    requested = binding["model_alias"]
    if llama:
        route = "/completion"
        params.update(n_predict=max_new_tokens, cache_prompt=False)
        if binding["adapter_id"]:
            params["lora"] = [dict(id=0, scale=1 if adapter_id else 0)]
    else:
        route = "/v1/completions"
        if adapter_id:
            requested = binding["adapter_alias"]
        params.update(model=requested, max_tokens=max_new_tokens)
    try:
        with httpx.Client(
            base_url=binding["endpoint"], timeout=timeout, trust_env=False
        ) as client:
            result = _read(client.post(route, json=params))
    except httpx.TimeoutException as exc:
        raise subprocess.TimeoutExpired(binding["engine"], timeout) from exc
    except httpx.HTTPError as exc:
        raise ValueError(f"Managed inference request failed. {exc}") from exc
    if not isinstance(result, dict) or result.get("model") != requested:
        raise ValueError(f"Server did not confirm requested model {requested}")
    if llama:
        if binding["adapter_id"]:
            settings = result.get("generation_settings") or {}
            if not isinstance(settings, dict) or settings.get("lora") != params["lora"]:
                raise ValueError(
                    "This llama.cpp release did not confirm the requested per-request LoRA scale. The result cannot be used for comparison."
                )
        text = result.get("content")
        used, produced = result.get("tokens_evaluated"), result.get("tokens_predicted")
    else:
        choices = result.get("choices")
        if (
            not isinstance(choices, list)
            or len(choices) != 1
            or not isinstance(choices[0], dict)
        ):
            raise ValueError("Expected a single vLLM completion")
        text = choices[0].get("text")
        usage = result.get("usage") or {}
        if not isinstance(usage, dict):
            raise ValueError("Engine returned malformed token counts")
        used, produced = usage.get("prompt_tokens"), usage.get("completion_tokens")
    if not isinstance(text, str) or any(
        type(x) is not int or x < 0 for x in (used, produced)
    ):
        raise ValueError(
            "Engine returned an invalid completion or missing token counts"
        )
    return dict(
        text=text,
        input_tokens=used,
        output_tokens=produced,
        active_adapter=adapter_id,
        model=requested,
    )
