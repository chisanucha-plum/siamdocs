"""Shared tiny helpers & extraction prompts used across data, train, and eval."""

from __future__ import annotations

import base64
import json
import mimetypes
import re
from pathlib import Path
from typing import Any

THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
JSON_TAG_RE = re.compile(r"<json>(.*?)</json>", re.DOTALL)
FATAL_PARSE_PREFIXES = (
    "schema_error",
    "invalid_json",
    "markdown_fence",
    "missing_json",
    "json_root",
)

SYSTEM_DIRECT = (
    "You are a precise Thai financial document extraction engine. "
    "Return ONLY a single valid JSON object matching the SiamDoc schema. "
    "Use null for missing fields. Do not include markdown fences."
)
SYSTEM_COT = (
    "You are a precise Thai financial document extraction engine. "
    "Output exactly <think>...</think> (brief verification of dates BE->CE, tax IDs, and totals) "
    "followed by <json>...</json> matching the SiamDoc schema."
)
USER_PROMPT = (
    "Extract all fields from this Thai document image into JSON. "
    "Convert dates to YYYY-MM-DD (Christian Era), strip dashes from 13-digit Tax IDs, "
    "output pure numbers, and keep Thai text exact."
)
SYSTEM_CODE_GRADE_COT = (
    "You are a fair Thai computer science teaching assistant. "
    "Output exactly <think>...</think> (code/output trace, bug check, rubric scoring, sum check) "
    "followed by <json>...</json> matching configs/schema_code_grade.json."
)
SYSTEM_CODE_GRADE_DIRECT = (
    "You are a fair Thai computer science teaching assistant. "
    "Return ONLY a single valid JSON object matching configs/schema_code_grade.json. "
    "Do not include markdown fences."
)
USER_CODE_GRADE_PROMPT = (
    "Grade this student coding submission against the provided rubric. "
    "Verify criterion bounds, exact total score sum, and verdict threshold."
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def encode_image_data_url(image_path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(str(image_path))
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type or 'image/png'};base64,{b64}"
