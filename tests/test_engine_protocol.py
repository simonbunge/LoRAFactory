"""Behavior of the actual HTTP protocol across managed inference engines."""

import json
import subprocess

import httpx
import pytest

from lorafactory import engine_protocol


@pytest.fixture
def transport(monkeypatch):
    client = httpx.Client
    requests = []

    def configure(handler):
        def dispatch(request):
            requests.append(request)
            return handler(request)

        def open_client(*args, **kwargs):
            assert kwargs.get("trust_env") is False
            return client(*args, transport=httpx.MockTransport(dispatch), **kwargs)

        monkeypatch.setattr(engine_protocol.httpx, "Client", open_client)
        return requests

    return configure


@pytest.fixture(params=["llama.cpp", "vllm"])
def server(request, tmp_path):
    return {
        "engine": request.param,
        "endpoint": "http://127.0.0.1:19081",
        "model_alias": "lf-base",
        "adapter_alias": "lf-adapter",
        "adapter_id": "adapter-123",
        "variables": {"ADAPTER": str(tmp_path / "adapter.gguf")},
    }


def ready_response(server, request):
    if request.url.path == "/health":
        return httpx.Response(200, json={"status": "ok"})
    if request.url.path == "/v1/models":
        names = [server["model_alias"]]
        if server["engine"] == "vllm":
            names.append(server["adapter_alias"])
        return httpx.Response(200, json={"data": [{"id": n} for n in names]})
    if request.url.path == "/lora-adapters":
        return httpx.Response(
            200, json=[{"id": 0, "path": server["variables"]["ADAPTER"], "scale": 1.0}]
        )
    raise AssertionError(request.url)


def test_ready_checks_the_served_model_and_adapter(server, transport):
    requests = transport(lambda request: ready_response(server, request))
    names = engine_protocol.ready(server)
    assert server["model_alias"] in names
    assert [r.url.path for r in requests[:2]] == ["/health", "/v1/models"]
    if server["engine"] == "llama.cpp":
        assert requests[2].url.path == "/lora-adapters"
    else:
        assert server["adapter_alias"] in names
        assert len(requests) == 2


def test_base_only_ready_does_not_require_an_adapter(server, transport):
    server["adapter_id"] = None
    requests = transport(lambda request: ready_response(server, request))
    assert server["model_alias"] in engine_protocol.ready(server)
    assert all(r.url.path != "/lora-adapters" for r in requests)


@pytest.mark.parametrize(
    "problem",
    ["health", "model", "malformed_models", "malformed_model_id", "missing_adapter"],
)
def test_ready_rejects_health_or_model_identity_mismatch(server, transport, problem):
    def dispatch(request):
        if problem == "health" and request.url.path == "/health":
            return httpx.Response(503, json={"status": "loading"})
        if request.url.path == "/v1/models":
            if problem == "model":
                return httpx.Response(200, json={"data": [{"id": "wrong"}]})
            if problem == "malformed_models":
                return httpx.Response(200, json={"data": {"id": "lf-base"}})
            if problem == "malformed_model_id":
                return httpx.Response(200, json={"data": [{"id": ["lf-base"]}]})
            if problem == "missing_adapter" and server["engine"] == "vllm":
                return httpx.Response(200, json={"data": [{"id": "lf-base"}]})
        if problem == "missing_adapter" and request.url.path == "/lora-adapters":
            return httpx.Response(200, json=[])
        return ready_response(server, request)

    transport(dispatch)
    with pytest.raises(ValueError):
        engine_protocol.ready(server)


@pytest.mark.parametrize(
    "bad_adapter",
    [
        [],
        [{"id": 0, "path": "wrong.gguf", "scale": 1}],
        [{"id": 0, "path": "EXPECTED", "scale": 0}],
        [{"id": 1, "path": "EXPECTED", "scale": 1}],
        [{"id": 0, "path": "EXPECTED", "scale": 1}] * 2,
    ],
)
@pytest.mark.parametrize("server", ["llama.cpp"], indirect=True)
def test_llama_ready_rejects_other_adapter_or_scale(server, transport, bad_adapter):
    entries = [
        dict(
            item,
            path=server["variables"]["ADAPTER"]
            if item["path"] == "EXPECTED"
            else item["path"],
        )
        for item in bad_adapter
    ]
    transport(
        lambda request: (
            httpx.Response(200, json=entries)
            if request.url.path == "/lora-adapters"
            else ready_response(server, request)
        )
    )
    with pytest.raises(ValueError, match="adapter"):
        engine_protocol.ready(server)


def completion_response(server, body):
    if server["engine"] == "llama.cpp":
        return {
            "model": "lf-base",
            "content": "result",
            "tokens_evaluated": 5,
            "tokens_predicted": 3,
            "generation_settings": {"lora": body.get("lora")},
        }
    return {
        "model": body["model"],
        "choices": [{"text": "result"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3},
    }


@pytest.mark.parametrize("adapted", [False, True])
def test_completions_use_explicit_model_and_adapter_per_request(
    server, transport, adapted
):
    def dispatch(request):
        body = json.loads(request.content)
        return httpx.Response(200, json=completion_response(server, body))

    requests = transport(dispatch)
    selected = server["adapter_id"] if adapted else None
    result = engine_protocol.complete(
        server, "hello", adapter_id=selected, max_new_tokens=3, seed=42, timeout=7
    )
    (request,) = requests
    body = json.loads(request.content)
    assert body["prompt"] == "hello" and body["seed"] == 42
    assert result["active_adapter"] == selected
    assert (result["input_tokens"], result["output_tokens"]) == (5, 3)
    if server["engine"] == "llama.cpp":
        assert request.url.path == "/completion"
        assert body["n_predict"] == 3 and body["cache_prompt"] is False
        assert body["lora"] == [{"id": 0, "scale": 1 if adapted else 0}]
        assert result["model"] == "lf-base"
    else:
        assert request.url.path == "/v1/completions"
        assert body["max_tokens"] == 3
        assert body["model"] == ("lf-adapter" if adapted else "lf-base")
        assert result["model"] == body["model"]


def test_unloaded_adapter_is_rejected_before_network(server, transport):
    requests = transport(lambda _: pytest.fail("wrong adapter reached the network"))
    with pytest.raises(ValueError, match="not loaded"):
        engine_protocol.complete(
            server, "hello", adapter_id="other", max_new_tokens=3, seed=0, timeout=1
        )
    assert not requests


def test_base_only_server_completes_without_an_adapter_control(server, transport):
    server["adapter_id"] = None
    server["adapter_alias"] = None

    def dispatch(request):
        body = json.loads(request.content)
        return httpx.Response(200, json=completion_response(server, body))

    requests = transport(dispatch)
    result = engine_protocol.complete(
        server, "hello", adapter_id=None, max_new_tokens=3, seed=0, timeout=1
    )
    body = json.loads(requests[0].content)
    assert "lora" not in body
    assert result["model"] == "lf-base" and result["active_adapter"] is None


@pytest.mark.parametrize(
    "problem",
    [
        "wrong_model",
        "wrong_adapter",
        "missing_counts",
        "negative_count",
        "bool_count",
        "non_text",
        "malformed_metadata",
    ],
)
def test_malformed_or_unconfirmed_completion_is_rejected(server, transport, problem):
    def dispatch(request):
        body = json.loads(request.content)
        reply = completion_response(server, body)
        if problem == "wrong_model":
            reply["model"] = "other"
        elif problem == "wrong_adapter":
            if server["engine"] == "llama.cpp":
                reply["generation_settings"]["lora"][0]["scale"] = 0
            else:
                reply["model"] = server["model_alias"]
        elif problem == "missing_counts":
            if server["engine"] == "llama.cpp":
                reply.pop("tokens_predicted")
            else:
                reply["usage"].pop("completion_tokens")
        elif problem in ("negative_count", "bool_count"):
            count = -1 if problem == "negative_count" else True
            if server["engine"] == "llama.cpp":
                reply["tokens_predicted"] = count
            else:
                reply["usage"]["completion_tokens"] = count
        elif problem == "malformed_metadata":
            if server["engine"] == "llama.cpp":
                reply["generation_settings"] = ["lora"]
            else:
                reply["usage"] = ["prompt_tokens", "completion_tokens"]
        else:
            if server["engine"] == "llama.cpp":
                reply["content"] = None
            else:
                reply["choices"][0]["text"] = None
        return httpx.Response(200, json=reply)

    transport(dispatch)
    with pytest.raises(ValueError):
        engine_protocol.complete(
            server,
            "hello",
            adapter_id=server["adapter_id"],
            max_new_tokens=3,
            seed=0,
            timeout=1,
        )


@pytest.mark.parametrize("failure", ["http", "json", "timeout", "network"])
def test_transport_failures_are_reported(server, transport, failure):
    def dispatch(request):
        if failure == "http":
            return httpx.Response(503, text="unavailable")
        if failure == "json":
            return httpx.Response(200, text="not json")
        if failure == "timeout":
            raise httpx.ReadTimeout("timed out", request=request)
        raise httpx.ConnectError("offline", request=request)

    transport(dispatch)
    expected = subprocess.TimeoutExpired if failure == "timeout" else ValueError
    with pytest.raises(expected):
        engine_protocol.complete(
            server, "hello", adapter_id=None, max_new_tokens=3, seed=0, timeout=1
        )
