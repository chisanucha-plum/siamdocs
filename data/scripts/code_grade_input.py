"""Hybrid input router for student coding submissions (screenshots, code files, PDF text).

Avoids rasterizing plain source code text into images (saves VRAM/tokens and preserves exact syntax).
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

from common import USER_CODE_GRADE_PROMPT

CODE_EXTS = frozenset({".py", ".c", ".cpp", ".h", ".hpp", ".java", ".js", ".ts", ".sql", ".txt", ".md"})
IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp"})


def anonymize_student_id(raw_id: str, salt: str = "siamdoc") -> str:
    """Deterministic short SHA-256 hash so student IDs are never stored raw (PDPA)."""
    digest = hashlib.sha256(f"{salt}:{raw_id.strip()}".encode("utf-8")).hexdigest()
    return f"stu_{digest[:12]}"


def _extract_pdf_text(pdf_path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("Install `pypdf` to extract embedded text from PDF submissions.") from exc
    return "\n\n".join(page.extract_text() or "" for page in PdfReader(str(pdf_path)).pages).strip()


def build_submission_input(record: dict[str, Any]) -> dict[str, Any]:
    """Route a submission record into {input_kind, text, image_paths}."""
    code_parts: list[str] = []
    image_paths: list[Path] = []
    has_pdf = False

    if record.get("assignment_prompt"):
        code_parts.append(f"Assignment:\n{record['assignment_prompt']}")
    if record.get("rubric"):
        code_parts.append(f"Rubric:\n{record['rubric']}")
    if record.get("code_text"):
        code_parts.append(f"Source Code:\n{record['code_text']}")

    if record.get("code_path"):
        p = Path(record["code_path"])
        ext = p.suffix.lower()
        if ext == ".pdf":
            has_pdf = True
            code_parts.append(f"PDF Extracted Text ({p.name}):\n{_extract_pdf_text(p)}")
        elif ext in CODE_EXTS:
            code_parts.append(f"Source Code ({p.name}):\n{p.read_text(encoding='utf-8')}")
        elif ext in IMAGE_EXTS:
            image_paths.append(p)
        else:
            raise ValueError(f"Unsupported code_path extension: {ext}")

    for img_key in ("screenshot_path", "image_path"):
        if record.get(img_key):
            p = Path(record[img_key])
            if p not in image_paths:
                image_paths.append(p)

    has_text = bool(record.get("code_text") or (record.get("code_path") and not has_pdf and not image_paths) or (record.get("code_path") and Path(record["code_path"]).suffix.lower() in CODE_EXTS))
    if has_pdf:
        input_kind = "pdf_mixed"
    elif has_text and image_paths:
        input_kind = "code_plus_screenshot"
    elif image_paths:
        input_kind = "screenshot"
    elif has_text:
        input_kind = "code_file"
    else:
        raise ValueError(f"Record {record.get('doc_id') or record.get('submission_id')} has no code or image input.")

    body = "\n\n".join(code_parts)
    prompt_text = f"{USER_CODE_GRADE_PROMPT}\n\n{body}".strip() if body else USER_CODE_GRADE_PROMPT
    return {"input_kind": input_kind, "text": prompt_text, "image_paths": image_paths}
