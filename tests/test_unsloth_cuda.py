"""Unit checks for the CUDA connector, using deliberately fake ML dependencies."""

import json
import sys
import types
from pathlib import Path

import pytest

from lorafactory import unsloth_cuda


@pytest.fixture
def training_config(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    return {
        "base": str(base),
        "output": str(tmp_path / "run" / "adapter"),
        "rows": [{"input_ids": [4, 5, 6], "labels": [-100, 5, 6]}],
        "validation": [{"input_ids": [7, 8], "labels": [-100, 8]}],
        "preset": {
            "device": "cuda",
            "dtype": "float16",
            "quantization": "4bit",
            "optimizer": "AdamW",
            "schedule": "constant",
            "selection": "best_validation",
            "rank": 4,
            "alpha": 8,
            "dropout": 0.0,
            "target_modules": ["q_proj", "v_proj"],
            "steps": 4,
            "save_steps": 2,
            "learning_rate": 0.0002,
            "weight_decay": 0.01,
            "gradient_clip": 1.0,
            "micro_batch": 1,
            "accumulation": 2,
            "max_length": 32,
            "seed": 42,
        },
    }


def test_collation_preserves_labels_and_masks_padding():
    torch = types.SimpleNamespace(tensor=lambda x, dtype: x, long="long")
    collator = unsloth_cuda._collator(torch, 99)
    batch = collator(
        [
            {"input_ids": [4, 5, 6], "labels": [-100, 5, 6]},
            {"input_ids": [7, 8], "labels": [-100, 8]},
        ]
    )
    assert batch == {
        "input_ids": [[4, 5, 6], [7, 8, 99]],
        "labels": [[-100, 5, 6], [-100, 8, -100]],
        "attention_mask": [[1, 1, 1], [1, 1, 0]],
    }


def test_pretokenized_validation_and_capabilities(training_config):
    rows, valid, options = unsloth_cuda._training_options(training_config)
    assert rows[0]["labels"] == [-100, 5, 6]
    assert valid[0]["labels"] == [-100, 8]
    assert options["dataset_kwargs"] == {"skip_prepare_dataset": True}
    assert options["load_best_model_at_end"] is True
    assert options["eval_steps"] == options["save_steps"] == 2
    assert options["packing"] is False
    training_config["rows"][0]["labels"] = [-100, -100, -100]
    with pytest.raises(ValueError, match="no supervised tokens"):
        unsloth_cuda._training_options(training_config)
    training_config["rows"][0]["labels"] = [-100, 5, 6]
    training_config["recovery"] = {"mode": "exact"}
    with pytest.raises(ValueError, match="recovery is not yet supported"):
        unsloth_cuda._training_options(training_config)


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("device", "mps", "device=cuda"),
        ("dtype", "float32", "float16 or bfloat16"),
        ("quantization", "8bit", "none or 4bit"),
        ("schedule", "linear", "constant schedule"),
    ],
)
def test_invalid_cuda_combinations_are_rejected(training_config, key, value, reason):
    training_config["preset"][key] = value
    with pytest.raises(ValueError, match=reason):
        unsloth_cuda._training_options(training_config)


def test_best_selection_needs_validation(training_config):
    training_config["validation"] = []
    with pytest.raises(ValueError, match="requires validation"):
        unsloth_cuda._training_options(training_config)


def test_train_invokes_unsloth_trl_and_exports_peft(
    monkeypatch, training_config, capsys
):
    observed = {}

    class Tokenizer:
        pad_token_id = 0

        def save_pretrained(self, path):
            Path(path, "tokenizer.json").write_text("{}")

    class Model:
        is_loaded_in_4bit = True

        def named_modules(self):
            return [
                ("model.layers.0.q_proj", object()),
                ("model.layers.0.v_proj", object()),
            ]

        def save_pretrained(self, path, safe_serialization):
            observed["safe_serialization"] = safe_serialization
            Path(path, "adapter_model.safetensors").write_bytes(b"test-double")
            Path(path, "adapter_config.json").write_text("{}")

    class FastLanguageModel:
        @staticmethod
        def from_pretrained(**kwargs):
            observed["load"] = kwargs
            return Model(), Tokenizer()

        @staticmethod
        def get_peft_model(model, **kwargs):
            observed["peft"] = kwargs
            model.peft_config = {
                "default": types.SimpleNamespace(
                    r=kwargs["r"],
                    lora_alpha=kwargs["lora_alpha"],
                    lora_dropout=kwargs["lora_dropout"],
                    target_modules=set(kwargs["target_modules"]),
                )
            }
            return model

    class Dataset:
        @staticmethod
        def from_list(rows):
            return rows

    class SFTConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)
            observed["options"] = kwargs

    class SFTTrainer:
        def __init__(self, **kwargs):
            self.model = kwargs["model"]
            self.args = kwargs["args"]
            self.callback = kwargs["callbacks"][0]
            self.state = types.SimpleNamespace(
                global_step=4,
                best_global_step=2,
                best_model_checkpoint=str(Path(self.args.output_dir) / "checkpoint-2"),
                log_history=[{"step": 1, "loss": 1.2}, {"step": 2, "eval_loss": 0.8}],
            )
            observed["train"] = kwargs["train_dataset"]
            observed["validation"] = kwargs["eval_dataset"]
            observed["batch"] = kwargs["data_collator"](
                kwargs["train_dataset"] + kwargs["eval_dataset"]
            )

        def train(self):
            self.callback.on_log(
                self.args, self.state, None, {"loss": 1.2, "learning_rate": 0.0002}
            )
            self.callback.on_save(self.args, self.state, None)

    torch = types.ModuleType("torch")
    torch.float16, torch.bfloat16, torch.long = "float16", "bfloat16", "long"
    torch.version = types.SimpleNamespace(hip=None)
    torch.tensor = lambda x, dtype: x
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: True, is_bf16_supported=lambda: True
    )
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(
        sys.modules,
        "unsloth",
        types.SimpleNamespace(FastLanguageModel=FastLanguageModel),
    )
    monkeypatch.setitem(sys.modules, "datasets", types.SimpleNamespace(Dataset=Dataset))
    monkeypatch.setitem(
        sys.modules,
        "trl",
        types.SimpleNamespace(SFTConfig=SFTConfig, SFTTrainer=SFTTrainer),
    )
    monkeypatch.setitem(
        sys.modules, "transformers", types.SimpleNamespace(TrainerCallback=object)
    )
    monkeypatch.setenv("HF_HUB_OFFLINE", "0")

    result = unsloth_cuda.train(training_config)
    assert observed["load"]["model_name"] == training_config["base"]
    assert observed["load"]["use_exact_model_name"] is True
    assert observed["load"]["local_files_only"] is True
    assert observed["load"]["trust_remote_code"] is False
    assert observed["load"]["load_in_4bit"] is True
    assert observed["load"]["device_map"] == {"": "cuda:0"}
    assert observed["peft"]["target_modules"] == ["q_proj", "v_proj"]
    assert observed["batch"]["labels"] == [[-100, 5, 6], [-100, 8, -100]]
    assert observed["safe_serialization"] is True
    assert result["selected_step"] == 2
    assert result["exact_resume_supported"] is False
    assert result["validation"] == [{"step": 2, "validation_loss": 0.8}]
    assert __import__("os").environ["HF_HUB_OFFLINE"] == "1"
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [event["event"] for event in events] == ["step", "checkpoint"]

    torch.cuda.is_available = lambda: False
    with pytest.raises(ValueError, match="NVIDIA CUDA device"):
        unsloth_cuda.train(training_config)
    torch.cuda.is_available = lambda: True
    torch.version.hip = "6.0"
    with pytest.raises(ValueError, match="NVIDIA CUDA"):
        unsloth_cuda.train(training_config)
    torch.version.hip = None
    Model.is_loaded_in_4bit = False
    with pytest.raises(ValueError, match="quantization differs"):
        unsloth_cuda.train(training_config)
