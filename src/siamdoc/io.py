"""Shared I/O helpers, PDPA anonymization, regex tags, and task prompts."""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import re
from pathlib import Path
from typing import Any

THINK_TAG_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
JSON_TAG_RE = re.compile(r"<json>(.*?)</json>", re.DOTALL)
FATAL_PARSE_PREFIXES = (
    "schema_error",
    "invalid_json",
    "markdown_fence",
    "missing_json",
    "json_root",
)

PROMPTS: dict[tuple[str, str], tuple[str, str]] = {
    ("thai_doc", "direct_json"): (
        "You are a precise Thai financial document extraction engine. "
        "Return ONLY a single valid JSON object matching the SiamDoc schema. "
        "Use null for missing fields. Do not include markdown fences.",
        "Extract all fields from this Thai document image into JSON. "
        "Convert dates to YYYY-MM-DD (Christian Era), strip dashes from 13-digit Tax IDs, "
        "output pure numbers, and keep Thai text exact.",
    ),
    ("thai_doc", "cot_json"): (
        "You are a precise Thai financial document extraction engine. "
        "Output exactly <think>...</think> (brief verification of dates BE->CE, tax IDs, totals) "
        "followed by <json>...</json> matching the SiamDoc schema.",
        "Extract all fields from this Thai document image into JSON. "
        "Convert dates to YYYY-MM-DD (Christian Era), strip dashes from 13-digit Tax IDs, "
        "output pure numbers, and keep Thai text exact.",
    ),
    ("code_grade", "direct_json"): (
        "You are a fair Thai computer science teaching assistant. "
        "Return ONLY a single valid JSON object matching configs/schema_code_grade.json. "
        "Do not include markdown fences.",
        "Grade this student coding submission against the provided rubric. "
        "Verify criterion bounds, exact total score sum, and verdict threshold.",
    ),
    ("code_grade", "cot_json"): (
        "You are a fair Thai computer science teaching assistant. "
        "Output exactly <think>...</think> (trace, bug check, rubric scoring, sum check) "
        "followed by <json>...</json> matching configs/schema_code_grade.json.",
        "Grade this student coding submission against the provided rubric. "
        "Verify criterion bounds, exact total score sum, and verdict threshold.",
    ),
}


def get_prompts(task: str = "thai_doc", mode: str = "direct_json") -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for the given task and output mode."""
    return PROMPTS[(task, mode)]


def load_jsonl(file_path: Path) -> list[dict[str, Any]]:
    with file_path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def save_jsonl(records: list[dict[str, Any]], file_path: Path) -> None:
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def encode_image_data_url(image_path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(str(image_path))
    encoded = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type or 'image/png'};base64,{encoded}"


def anonymize_student_id(raw_student_id: str, salt: str = "siamdoc") -> str:
    """Hash raw student ID deterministically so personal IDs are never stored (PDPA)."""
    digest = hashlib.sha256(f"{salt}:{raw_student_id.strip()}".encode()).hexdigest()
    return f"stu_{digest[:12]}"
