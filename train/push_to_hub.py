"""Validate and upload SiamDoc artifacts (adapter / merged / gguf) to Hugging Face Hub.

Refs:
  - Model Cards spec: https://huggingface.co/docs/hub/model-cards
  - Upload guide (`create_repo`, `HfApi.upload_folder`): https://huggingface.co/docs/huggingface_hub/guides/upload
"""

from __future__ import annotations

import argparse
from pathlib import Path

IGNORE_PATTERNS = ["*.env", ".env*", "*.tmp", "__pycache__/*", "*.pyc", "data/raw/*"]
DEFAULT_CARD_TEMPLATE = Path("hub/MODEL_CARD.md")


def validate_release_dir(folder: Path, artifact_type: str) -> list[str]:
    """Return list of validation errors for a release directory before uploading."""
    if not folder.is_dir():
        return [f"directory_not_found: {folder}"]

    files = [p for p in folder.rglob("*") if p.is_file()]
    names = {p.name for p in files}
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
    text = template_path.read_text(encoding="utf-8")
    return text.replace("__REPO_ID__", repo_id).replace("__BASE_MODEL__", base_model)


def push_to_hub(
    folder: Path,
    repo_id: str,
    artifact_type: str,
    base_model: str,
    *,
    card_template: Path = DEFAULT_CARD_TEMPLATE,
    private: bool = False,
    dry_run: bool = False,
    overwrite_card: bool = False,
    commit_message: str | None = None,
) -> None:
    errors = validate_release_dir(folder, artifact_type)
    if errors:
        raise SystemExit(f"Release validation failed: {errors}")

    readme_path = folder / "README.md"
    if (overwrite_card or not readme_path.exists()) and card_template.exists():
        card_text = render_model_card(card_template, repo_id=repo_id, base_model=base_model)
        if dry_run:
            print(f"[dry-run] Would write model card -> {readme_path} ({len(card_text)} chars)")
        else:
            readme_path.write_text(card_text, encoding="utf-8")

    msg = commit_message or f"Upload SiamDoc ({artifact_type}) from {base_model}"
    if dry_run:
        print(
            f"[dry-run] Validated {folder} ({artifact_type}) -> "
            f"https://huggingface.co/{repo_id} (private={private})"
        )
        return

    try:
        from huggingface_hub import HfApi, create_repo
    except ImportError as exc:
        raise SystemExit('Missing dependency. Install: pip install -e ".[hub]"') from exc

    create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    HfApi().upload_folder(
        folder_path=str(folder),
        repo_id=repo_id,
        repo_type="model",
        commit_message=msg,
        ignore_patterns=IGNORE_PATTERNS,
    )
    print(f"Uploaded -> https://huggingface.co/{repo_id}")


def main() -> None:
    p = argparse.ArgumentParser(description="Validate & upload SiamDoc model to Hugging Face Hub.")
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--repo-id", required=True, help="e.g. chisanucha-plum/siamdoc-qwen3vl-4b-gguf")
    p.add_argument("--artifact-type", choices=("adapter", "merged", "gguf"), required=True)
    p.add_argument("--base-model", default="Qwen/Qwen3-VL-4B-Instruct")
    p.add_argument("--card-template", type=Path, default=DEFAULT_CARD_TEMPLATE)
    p.add_argument("--private", action="store_true")
    p.add_argument("--overwrite-card", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--commit-message", default=None)
    a = p.parse_args()
    push_to_hub(
        a.folder,
        a.repo_id,
        a.artifact_type,
        a.base_model,
        card_template=a.card_template,
        private=a.private,
        dry_run=a.dry_run,
        overwrite_card=a.overwrite_card,
        commit_message=a.commit_message,
    )


if __name__ == "__main__":
    main()
