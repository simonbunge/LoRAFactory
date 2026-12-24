"""Server plans bind reviewed inputs and produce safe argument vectors."""

import pytest

from lorafactory import engine_commands, engine_installs
from lorafactory.catalog import Catalog
from lorafactory.store import Store


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    store = Store(tmp_path / "workspace")
    catalog = Catalog(store)
    installation = {
        "id": "installation",
        "engine": "llama.cpp",
        "target": "metal",
        "tag": "b123",
        "fingerprint": "fingerprint",
        "directory": str(tmp_path / "engine directory"),
        "executable": str(tmp_path / "engine directory" / "llama-server"),
    }
    monkeypatch.setattr(
        engine_installs, "verified_installation", lambda _store, _id: installation
    )
    source = tmp_path / "model directory"
    source.mkdir()
    (source / "model.gguf").write_bytes(b"gguf model")
    model = catalog.import_local(str(source), "model", linked=True)
    adapter_source = tmp_path / "adapter directory"
    adapter_source.mkdir()
    (adapter_source / "adapter.gguf").write_bytes(b"gguf adapter")
    adapter = catalog.import_local(
        str(adapter_source),
        "adapter",
        linked=True,
        metadata={
            "target_base_id": model["id"],
            "target_base_digest": model["manifest_digest"],
        },
    )
    request = {
        "name": "Test server",
        "installation_id": installation["id"],
        "model_id": model["id"],
        "port": 19984,
    }
    return store, catalog, installation, model, adapter, source, adapter_source, request


@pytest.mark.parametrize("engine", ["llama.cpp", "vllm"])
@pytest.mark.parametrize("adapter", [False, True])
def test_default_templates_preserve_literal_windows_paths_and_spaces(engine, adapter):
    variables = {
        "EXECUTABLE": r"C:\Program Files\LoRAFactory\engine.exe",
        "MODEL": r"C:\Data Files\model $name \model.gguf",
        "HOST": "127.0.0.1",
        "PORT": "19984",
    }
    if adapter:
        variables["ADAPTER"] = r"C:\Data Files\adapter ${HOST}\adapter.gguf"
    template = engine_commands.DEFAULTS[engine][
        "adapter_template" if adapter else "base_template"
    ]
    argv = engine_commands.compile_argv(engine, template, variables)
    assert argv[0] == variables["EXECUTABLE"]
    assert variables["MODEL"] in argv
    assert argv[argv.index("--host") + 1] == variables["HOST"]
    assert argv[argv.index("--port") + 1] == variables["PORT"]
    if engine == "llama.cpp":
        assert argv[argv.index("--model") + 1] == variables["MODEL"]
        assert argv[argv.index("--alias") + 1] == "lf-base"
        assert ("--lora" in argv) is adapter
        if adapter:
            assert argv[argv.index("--lora") + 1] == variables["ADAPTER"]
    else:
        assert argv[1:3] == ["serve", variables["MODEL"]]
        assert argv[argv.index("--served-model-name") + 1] == "lf-base"
        assert ("--enable-lora" in argv) is adapter
        if adapter:
            assert argv[argv.index("--lora-modules") + 1] == (
                "lf-adapter=" + variables["ADAPTER"]
            )


@pytest.mark.parametrize(
    "engine,options,expected",
    [
        (
            "llama.cpp",
            "--ctx-size '2048' --threads 3 --gpu-layers all",
            ["2048", "3", "all"],
        ),
        (
            "vllm",
            "--max-model-len '2048' --gpu-memory-utilization 0.75 --enforce-eager",
            ["2048", "0.75", "--enforce-eager"],
        ),
    ],
)
def test_safe_tuning_preserves_explicit_values(engine, options, expected):
    variables = {
        "EXECUTABLE": "/engine",
        "MODEL": "/model with spaces",
        "HOST": "127.0.0.1",
        "PORT": "19984",
    }
    template = engine_commands.DEFAULTS[engine]["base_template"] + " " + options
    argv = engine_commands.compile_argv(engine, template, variables)
    assert all(value in argv for value in expected)
    assert "/model with spaces" in argv


@pytest.mark.parametrize(
    "engine,alteration",
    [
        ("llama.cpp", lambda t: t.replace("${MODEL}", "/different-model")),
        ("llama.cpp", lambda t: t.replace("${HOST}", "0.0.0.0")),
        ("llama.cpp", lambda t: t.replace("${PORT}", "8080")),
        ("llama.cpp", lambda t: t.replace("lf-base", "different-name")),
        ("llama.cpp", lambda t: t + " --model /different-model"),
        ("llama.cpp", lambda t: t + " -m /different-model"),
        ("llama.cpp", lambda t: t + " --lora /unreviewed"),
        ("llama.cpp", lambda t: t + " --threads 3;touch"),
        ("vllm", lambda t: t.replace("${MODEL}", "/different-model")),
        ("vllm", lambda t: t.replace("${HOST}", "0.0.0.0")),
        ("vllm", lambda t: t + " --served-model-name different-name"),
        ("vllm", lambda t: t + " --trust-remote-code"),
        ("vllm", lambda t: t + " --gpu-memory-utilization 1.5"),
    ],
)
def test_unreviewed_inputs_options_and_shell_syntax_are_rejected(engine, alteration):
    variables = {
        "EXECUTABLE": "/engine",
        "MODEL": "/model",
        "HOST": "127.0.0.1",
        "PORT": "19984",
    }
    template = alteration(engine_commands.DEFAULTS[engine]["base_template"])
    with pytest.raises(ValueError):
        engine_commands.compile_argv(engine, template, variables)


def test_plan_preserves_gguf_ids_digests_and_launch_parameters(workspace):
    store, _, installation, model, adapter, source, adapter_source, request = workspace
    plan = engine_commands.plan_server(store, {**request, "adapter_id": adapter["id"]})
    assert plan["engine"] == "llama.cpp"
    assert plan["installation_id"] == installation["id"]
    assert plan["fingerprint"] == installation["fingerprint"]
    assert plan["model_id"] == model["id"]
    assert plan["model_digest"] == model["manifest_digest"]
    assert plan["adapter_id"] == adapter["id"]
    assert plan["adapter_digest"] == adapter["manifest_digest"]
    assert plan["variables"]["MODEL"] == str(source / "model.gguf")
    assert plan["variables"]["ADAPTER"] == str(adapter_source / "adapter.gguf")
    assert plan["argv"][plan["argv"].index("--model") + 1] == str(source / "model.gguf")
    assert plan["argv"][plan["argv"].index("--lora") + 1] == str(
        adapter_source / "adapter.gguf"
    )
    assert plan["endpoint"] == "http://127.0.0.1:19984"


def test_vllm_plan_supports_local_peft_adapter(workspace, tmp_path):
    store, catalog, installation, _, _, _, _, request = workspace
    installation.update(engine="vllm", target="cuda", executable=str(tmp_path / "vllm"))
    model_path = tmp_path / "model"
    model_path.mkdir()
    (model_path / "config.json").write_text("{}")
    (model_path / "model.safetensors").write_bytes(b"weights")
    model = catalog.import_local(str(model_path), "model", linked=True)
    adapter_path = tmp_path / "adapter"
    adapter_path.mkdir()
    (adapter_path / "adapter_config.json").write_text("{}")
    (adapter_path / "adapter_model.safetensors").write_bytes(b"weights")
    adapter = catalog.import_local(
        str(adapter_path),
        "adapter",
        linked=True,
        metadata={
            "target_base_id": model["id"],
            "target_base_digest": model["manifest_digest"],
        },
    )
    plan = engine_commands.plan_server(
        store, {**request, "model_id": model["id"], "adapter_id": adapter["id"]}
    )
    assert plan["argv"][1:3] == ["serve", str(model_path)]
    assert plan["argv"][plan["argv"].index("--lora-modules") + 1] == (
        "lf-adapter=" + str(adapter_path)
    )
    assert plan["model_id"] == model["id"] and plan["adapter_id"] == adapter["id"]


@pytest.mark.parametrize(
    "target,flag,expected",
    [
        ("cpu", "", "0"),
        ("cpu", " --gpu-layers 0", "0"),
        ("metal", " --gpu-layers 3", "3"),
        ("metal", " --gpu-layers all", "all"),
    ],
)
def test_llama_cpu_and_gpu_target_enforcement(workspace, target, flag, expected):
    store, _, installation, *_unused, request = workspace
    installation["target"] = target
    template = engine_commands.DEFAULTS["llama.cpp"]["base_template"] + flag
    plan = engine_commands.plan_server(store, {**request, "template": template})
    assert plan["argv"][plan["argv"].index("--gpu-layers") + 1] == expected


@pytest.mark.parametrize(
    "target,flag", [("cpu", "1"), ("cpu", "all"), ("metal", "0"), ("metal", "00")]
)
def test_conflicting_gpu_layers_fail_at_preview(workspace, target, flag):
    store, _, installation, *_unused, request = workspace
    installation["target"] = target
    template = (
        engine_commands.DEFAULTS["llama.cpp"]["base_template"] + " --gpu-layers " + flag
    )
    with pytest.raises(ValueError, match="CPU"):
        engine_commands.plan_server(store, {**request, "template": template})


def test_wrong_format_is_rejected_for_each_engine(workspace):
    store, catalog, installation, _, _, _, _, request = workspace
    other = store.imports / "invalid"
    other.mkdir()
    (other / "weights.txt").write_text("invalid")
    model = catalog.import_local(str(other), "model")
    with pytest.raises(ValueError, match="GGUF"):
        engine_commands.plan_server(store, {**request, "model_id": model["id"]})
    installation.update(engine="vllm", target="cuda")
    with pytest.raises(ValueError, match="vLLM needs a local model directory"):
        engine_commands.plan_server(store, {**request, "model_id": model["id"]})


def test_multiple_gguf_files_are_rejected(workspace, tmp_path):
    store, catalog, _, _, _, _, _, request = workspace
    source = tmp_path / "multiple-gguf"
    source.mkdir()
    (source / "first.gguf").write_bytes(b"first")
    (source / "second.gguf").write_bytes(b"second")
    model = catalog.import_local(str(source), "model")
    with pytest.raises(ValueError, match="single GGUF model"):
        engine_commands.plan_server(store, {**request, "model_id": model["id"]})


def test_vllm_rejects_adapter_without_peft_weights(workspace, tmp_path):
    store, catalog, installation, _, _, _, _, request = workspace
    installation.update(engine="vllm", target="cuda")
    model_source = tmp_path / "model"
    model_source.mkdir()
    (model_source / "config.json").write_text("{}")
    (model_source / "model.safetensors").write_bytes(b"weights")
    model = catalog.import_local(str(model_source), "model")
    adapter_source = tmp_path / "bad-adapter"
    adapter_source.mkdir()
    (adapter_source / "adapter_config.json").write_text("{}")
    adapter = catalog.import_local(
        str(adapter_source), "adapter", metadata={"target_base_id": model["id"]}
    )
    with pytest.raises(ValueError, match="vLLM needs a PEFT directory"):
        engine_commands.plan_server(
            store, {**request, "model_id": model["id"], "adapter_id": adapter["id"]}
        )


@pytest.mark.parametrize(
    "field,value",
    [
        ("host", "0.0.0.0"),
        ("host", "localhost"),
        ("port", 0),
        ("port", 80),
        ("port", 65536),
        ("port", True),
        ("name", " "),
    ],
)
def test_invalid_bindings_are_rejected(workspace, field, value):
    store, _, _, _, _, _, _, request = workspace
    with pytest.raises(ValueError):
        engine_commands.plan_server(store, {**request, field: value})


def test_wrong_catalogue_kind_is_rejected(workspace):
    store, _, _, _, adapter, _, _, request = workspace
    with pytest.raises(ValueError, match="catalogue model"):
        engine_commands.plan_server(store, {**request, "model_id": adapter["id"]})


@pytest.mark.parametrize(
    "base,revision",
    [(None, None), ("different-model", None), ("MATCH", "different-revision")],
)
def test_adapter_lineage_must_match_model_and_revision(
    workspace, tmp_path, base, revision
):
    store, catalog, _, model, _, _, _, request = workspace
    adapter_path = tmp_path / "other-adapter"
    adapter_path.mkdir()
    (adapter_path / "adapter.gguf").write_bytes(b"adapter")
    if base == "MATCH":
        base = model["id"]
    adapter = catalog.import_local(
        str(adapter_path),
        "adapter",
        linked=True,
        metadata={"target_base_id": base, "target_base_digest": revision},
    )
    with pytest.raises(ValueError, match="Bind the adapter|different target"):
        engine_commands.plan_server(store, {**request, "adapter_id": adapter["id"]})


@pytest.mark.parametrize("changed", ["model", "adapter"])
def test_changed_linked_asset_fails_preview_without_mutating_its_record(
    workspace, changed
):
    store, catalog, _, model, adapter, model_dir, adapter_dir, request = workspace
    path = (
        model_dir / "model.gguf" if changed == "model" else adapter_dir / "adapter.gguf"
    )
    before = catalog.get_asset(model["id"] if changed == "model" else adapter["id"])
    path.write_bytes(b"changed since import")
    with pytest.raises(ValueError, match="Catalogue .* changed"):
        engine_commands.plan_server(store, {**request, "adapter_id": adapter["id"]})
    after = catalog.get_asset(before["id"])
    assert before == after
