from pathlib import Path

import torch

from scripts.push_hub import render_model_card, validate_release_dir
from scripts.train import _configure_vision_modules, _upcast_trainable_params_to_fp32


def test_validate_release_artifacts_and_secret_block(tmp_path: Path):
    assert "missing_llm_gguf" in validate_release_dir(tmp_path, "gguf")
    (tmp_path / "siamdoc-llm-Q4_K_M.gguf").write_bytes(b"gguf")
    assert validate_release_dir(tmp_path, "gguf") == ["missing_mmproj_gguf"]
    (tmp_path / "mmproj-model-f16.gguf").write_bytes(b"mmproj")
    assert validate_release_dir(tmp_path, "gguf") == []

    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"w")
    assert validate_release_dir(tmp_path, "merged") == []

    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert validate_release_dir(tmp_path, "adapter") == []

    (tmp_path / ".env").write_text("TOKEN=x", encoding="utf-8")
    assert "forbidden_secret_file_detected" in validate_release_dir(tmp_path, "merged")


def test_render_model_card():
    card = render_model_card(
        Path("hub/MODEL_CARD.md"),
        repo_id="chisanucha-plum/siamdoc-4b-gguf",
        base_model="Qwen/Qwen3-VL-4B-Instruct",
    )
    assert "__REPO_ID__" not in card and "__BASE_MODEL__" not in card
    assert "chisanucha-plum/siamdoc-4b-gguf" in card


def test_configure_vision_modules_skips_uint8_and_upcasts_fp16_merger():
    class FakeModel:
        def __init__(self):
            self.params = [
                ("model.visual.merger.quant.weight", torch.zeros(4, dtype=torch.uint8)),
                ("model.visual.merger.norm.weight", torch.ones(4, dtype=torch.float16)),
                (
                    "model.visual.blocks.0.weight",
                    torch.ones(4, dtype=torch.float32, requires_grad=True),
                ),
            ]

        def named_parameters(self):
            return self.params

        def parameters(self):
            return [param for _, param in self.params]

    model = FakeModel()
    _configure_vision_modules(model, freeze_vision=True, train_merger=True)
    _upcast_trainable_params_to_fp32(model)
    assert model.params[0][1].requires_grad is False
    assert model.params[1][1].requires_grad is True
    assert model.params[1][1].dtype == torch.float32
    assert model.params[2][1].requires_grad is False
