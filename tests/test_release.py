from pathlib import Path

from scripts.push_hub import render_model_card, validate_release_dir
from siamdoc.io import anonymize_student_id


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
        repo_id="chisanucha-plum/siamdoc-ovisocr3-th",
        base_model="ATH-MaaS/OvisOCR3",
    )
    assert "__REPO_ID__" not in card and "__BASE_MODEL__" not in card
    assert "chisanucha-plum/siamdoc-ovisocr3-th" in card


def test_anonymize_student_id_is_deterministic_and_strips_whitespace():
    first = anonymize_student_id(" 66010001 ")
    second = anonymize_student_id("66010001")
    assert first == second
    assert first.startswith("stu_") and len(first) == 16
    assert "66010001" not in first
