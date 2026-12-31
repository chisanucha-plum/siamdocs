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

    file_names = {file_path.name for file_path in folder.rglob("*") if file_path.is_file()}
    errors: list[str] = []

    if any(name.startswith(".env") for name in file_names):
        errors.append("forbidden_secret_file_detected")

    if artifact_type == "adapter":
        if "adapter_config.json" not in file_names:
            errors.append("missing_adapter_config.json")
    elif artifact_type == "merged":
        if "config.json" not in file_names:
            errors.append("missing_config.json")
        if not any(name.endswith(".safetensors") for name in file_names):
            errors.append("missing_safetensors_weights")
    elif artifact_type == "gguf":
        has_llm_gguf = any(
            name.endswith(".gguf") and "mmproj" not in name.lower() for name in file_names
        )
        has_mmproj_gguf = any(
            name.endswith(".gguf") and "mmproj" in name.lower() for name in file_names
        )
        if not has_llm_gguf:
            errors.append("missing_llm_gguf")
        if not has_mmproj_gguf:
            errors.append("missing_mmproj_gguf")
    else:
        errors.append(f"unsupported_artifact_type: {artifact_type}")

    return errors


def render_model_card(template_path: Path, repo_id: str, base_model: str) -> str:
    template_text = template_path.read_text(encoding="utf-8")
    return template_text.replace("__REPO_ID__", repo_id).replace("__BASE_MODEL__", base_model)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate and upload SiamDoc model to Hugging Face Hub."
    )
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--artifact-type", choices=("adapter", "merged", "gguf"), required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen3-VL-4B-Instruct")
    parser.add_argument("--card-template", type=Path, default=DEFAULT_CARD_TEMPLATE)
    parser.add_argument("--private", action="store_true")
    parser.add_argument("--overwrite-card", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--commit-message", default=None)
    args = parser.parse_args()

    validation_errors = validate_release_dir(args.folder, args.artifact_type)
    if validation_errors:
        raise SystemExit(f"Release validation failed: {validation_errors}")

    readme_path = args.folder / "README.md"
    should_write_card = (
        args.overwrite_card or not readme_path.exists()
    ) and args.card_template.exists()
    if should_write_card:
        card_text = render_model_card(args.card_template, args.repo_id, args.base_model)
        if args.dry_run:
            print(f"[dry-run] Would write model card -> {readme_path} ({len(card_text)} chars)")
        else:
            readme_path.write_text(card_text, encoding="utf-8")

    if args.dry_run:
        print(
            f"[dry-run] Validated {args.folder} ({args.artifact_type}) -> "
            f"{args.repo_id} (private={args.private})"
        )
        return

    try:
        from huggingface_hub import HfApi, create_repo
    except ImportError as exc:
        raise SystemExit('Missing dependency. Install: pip install -e ".[hub]"') from exc

    create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    commit_message = (
        args.commit_message or f"Upload SiamDoc ({args.artifact_type}) from {args.base_model}"
    )
    HfApi().upload_folder(
        folder_path=str(args.folder),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message=commit_message,
        ignore_patterns=IGNORE_PATTERNS,
    )
    print(f"Uploaded to https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
