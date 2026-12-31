from pathlib import Path

from train.push_to_hub import render_model_card, validate_release_dir


def test_validate_gguf_release_dir(tmp_path: Path):
    assert "missing_llm_gguf" in validate_release_dir(tmp_path, "gguf")
    (tmp_path / "siamdoc-llm-Q4_K_M.gguf").write_bytes(b"gguf")
    assert validate_release_dir(tmp_path, "gguf") == ["missing_mmproj_gguf"]
    (tmp_path / "mmproj-model-f16.gguf").write_bytes(b"mmproj")
    assert validate_release_dir(tmp_path, "gguf") == []


def test_validate_merged_and_secret_detection(tmp_path: Path):
    (tmp_path / "config.json").write_text("{}", encoding="utf-8")
    (tmp_path / "model.safetensors").write_bytes(b"w")
    assert validate_release_dir(tmp_path, "merged") == []
    (tmp_path / ".env").write_text("TOKEN=secret", encoding="utf-8")
    assert "forbidden_secret_file_detected" in validate_release_dir(tmp_path, "merged")


def test_validate_adapter_and_render_card(tmp_path: Path):
    assert validate_release_dir(tmp_path, "adapter") == ["missing_adapter_config.json"]
    (tmp_path / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert validate_release_dir(tmp_path, "adapter") == []

    card = render_model_card(
        Path("hub/MODEL_CARD.md"),
        repo_id="chisanucha-plum/siamdoc-4b-gguf",
        base_model="Qwen/Qwen3-VL-4B-Instruct",
    )
    assert "__REPO_ID__" not in card
    assert "__BASE_MODEL__" not in card
    assert "chisanucha-plum/siamdoc-4b-gguf" in card
    assert "Qwen/Qwen3-VL-4B-Instruct" in card
