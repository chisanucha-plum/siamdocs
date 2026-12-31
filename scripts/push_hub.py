"""Validate and upload SiamDoc artifacts (adapter / merged / gguf) to Hugging Face Hub.

Refs:
  - Model Cards spec: https://huggingface.co/docs/hub/model-cards
  - Upload guide: https://huggingface.co/docs/huggingface_hub/guides/upload
"""

from __future__ import annotations

import argparse
from pathlib import Path

IGNORE_PATTERNS = ["*.env", ".env*", "*.tmp", "__pycache__/*", "*.pyc", "data/raw/*"]
DEFAULT_CARD_TEMPLATE = Path("hub/MODEL_CARD.md")


def validate_release_dir(folder: Path, artifact_type: str) -> list[str]:
    if not folder.is_dir():
        return [f"directory_not_found: {folder}"]
    names = {p.name for p in folder.rglob("*") if p.is_file()}
    errors: list[str] = []
    if any(n.startswith(".env") for n in names):
        errors.append("forbidden_secret_file_detected")
    if artifact_type == "adapter":
        if "adapter_config.json" not in names:
            errors.append("missing_adapter_config.json")
    elif artifact_type == "merged":
        if "config.json" not in names:
            errors.append("missing_config.json")
        if not any(n.endswith(".safetensors") for n in names):
            errors.append("missing_safetensors_weights")
    elif artifact_type == "gguf":
        if not any(n.endswith(".gguf") and "mmproj" not in n.lower() for n in names):
            errors.append("missing_llm_gguf")
        if not any(n.endswith(".gguf") and "mmproj" in n.lower() for n in names):
            errors.append("missing_mmproj_gguf")
    else:
        errors.append(f"unsupported_artifact_type: {artifact_type}")
    return errors


def render_model_card(template_path: Path, repo_id: str, base_model: str) -> str:
    return (
        template_path.read_text(encoding="utf-8")
        .replace("__REPO_ID__", repo_id)
        .replace("__BASE_MODEL__", base_model)
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Validate & upload SiamDoc model to Hugging Face Hub.")
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--repo-id", required=True)
    p.add_argument("--artifact-type", choices=("adapter", "merged", "gguf"), required=True)
    p.add_argument("--base-model", default="Qwen/Qwen3-VL-4B-Instruct")
    p.add_argument("--card-template", type=Path, default=DEFAULT_CARD_TEMPLATE)
    p.add_argument("--private", action="store_true")
    p.add_argument("--overwrite-card", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--commit-message", default=None)
    a = p.parse_args()

    errors = validate_release_dir(a.folder, a.artifact_type)
    if errors:
        raise SystemExit(f"Release validation failed: {errors}")

    readme = a.folder / "README.md"
    if (a.overwrite_card or not readme.exists()) and a.card_template.exists():
        card = render_model_card(a.card_template, a.repo_id, a.base_model)
        if a.dry_run:
            print(f"[dry-run] Would write model card -> {readme} ({len(card)} chars)")
        else:
            readme.write_text(card, encoding="utf-8")

    if a.dry_run:
        print(
            f"[dry-run] Validated {a.folder} ({a.artifact_type}) -> "
            f"{a.repo_id} (private={a.private})"
        )
        return

    try:
        from huggingface_hub import HfApi, create_repo
    except ImportError as exc:
        raise SystemExit('Missing dep. Install: pip install -e ".[hub]"') from exc

    create_repo(repo_id=a.repo_id, repo_type="model", private=a.private, exist_ok=True)
    HfApi().upload_folder(
        folder_path=str(a.folder),
        repo_id=a.repo_id,
        repo_type="model",
        commit_message=a.commit_message
        or f"Upload SiamDoc ({a.artifact_type}) from {a.base_model}",
        ignore_patterns=IGNORE_PATTERNS,
    )
    print(f"Uploaded -> https://huggingface.co/{a.repo_id}")


if __name__ == "__main__":
    main()
