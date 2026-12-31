"""Hybrid input router + multi-task Qwen3-VL dataset & assistant-masked collator."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from siamdoc.io import THINK_RE, get_prompts, load_jsonl

CODE_EXTS = frozenset(
    {".py", ".c", ".cpp", ".h", ".hpp", ".java", ".js", ".ts", ".sql", ".txt", ".md"}
)
IMAGE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp"})


def _extract_pdf_text(pdf_path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "Install `pypdf` to extract embedded text from PDF submissions."
        ) from exc
    return "\n\n".join(p.extract_text() or "" for p in PdfReader(str(pdf_path)).pages).strip()


def route_submission(record: dict[str, Any]) -> dict[str, Any]:
    """Route code_grade submissions: source text stays text; screenshots become images."""
    _, base_user = get_prompts("code_grade", "cot_json")
    parts: list[str] = []
    image_paths: list[Path] = []
    has_pdf = False
    has_text = bool(record.get("code_text"))

    for key, label in (
        ("assignment_prompt", "Assignment"),
        ("rubric", "Rubric"),
        ("code_text", "Source Code"),
    ):
        if record.get(key):
            parts.append(f"{label}:\n{record[key]}")

    if record.get("code_path"):
        p = Path(record["code_path"])
        ext = p.suffix.lower()
        if ext == ".pdf":
            has_pdf = True
            parts.append(f"PDF Extracted Text ({p.name}):\n{_extract_pdf_text(p)}")
        elif ext in CODE_EXTS:
            has_text = True
            parts.append(f"Source Code ({p.name}):\n{p.read_text(encoding='utf-8')}")
        elif ext in IMAGE_EXTS:
            image_paths.append(p)
        else:
            raise ValueError(f"Unsupported code_path extension: {ext}")

    for img_key in ("screenshot_path", "image_path"):
        if record.get(img_key):
            p = Path(record[img_key])
            if p not in image_paths:
                image_paths.append(p)

    if has_pdf:
        kind = "pdf_mixed"
    elif has_text and image_paths:
        kind = "code_plus_screenshot"
    elif image_paths:
        kind = "screenshot"
    elif has_text:
        kind = "code_file"
    else:
        raise ValueError(
            f"Record {record.get('doc_id') or record.get('submission_id')} has no input."
        )

    body = "\n\n".join(parts)
    return {
        "input_kind": kind,
        "text": f"{base_user}\n\n{body}".strip() if body else base_user,
        "image_paths": image_paths,
    }


def format_target(record: dict[str, Any], mode: str = "direct_json") -> str:
    parsed = record.get("parsed_json")
    if parsed is None:
        raise ValueError(
            f"Record {record.get('doc_id') or record.get('submission_id')} missing 'parsed_json'."
        )
    json_str = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
    if mode == "direct_json":
        return json_str
    if mode == "cot_json":
        m = THINK_RE.search(record.get("raw_output", ""))
        return f"<think>\n{m[1].strip() if m else ''}\n</think>\n<json>\n{json_str}\n</json>"
    raise ValueError(f"Unsupported mode: {mode}")


class SiamDocDataset:
    def __init__(self, jsonl_path: Path, mode: str = "direct_json") -> None:
        self.records = load_jsonl(jsonl_path)
        self.mode = mode

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        task = rec.get("task", "thai_doc")
        mode = rec.get("mode", self.mode)
        sys_prompt, user_prompt = get_prompts(task, mode)

        if task == "code_grade":
            routed = route_submission(rec)
            images = [Image.open(p).convert("RGB") for p in routed["image_paths"]]
            user_content = [{"type": "image"} for _ in images] + [
                {"type": "text", "text": routed["text"]}
            ]
        else:
            images = [Image.open(rec["image_path"]).convert("RGB")]
            user_content = [{"type": "image"}, {"type": "text", "text": user_prompt}]

        return {
            "id": rec.get("doc_id") or rec.get("submission_id"),
            "images": images,
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": sys_prompt}]},
                {"role": "user", "content": user_content},
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": format_target(rec, mode)}],
                },
            ],
        }


def make_collator(processor: Any, max_seq_length: int = 4096):
    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        full = [
            processor.apply_chat_template(
                ex["messages"], tokenize=False, add_generation_prompt=False
            )
            for ex in batch
        ]
        prompt = [
            processor.apply_chat_template(
                ex["messages"][:-1], tokenize=False, add_generation_prompt=True
            )
            for ex in batch
        ]
        images = [img for ex in batch for img in ex["images"]]
        inputs = processor(
            text=full,
            images=images or None,
            padding=True,
            truncation=True,
            max_length=max_seq_length,
            return_tensors="pt",
        )
        labels = inputs["input_ids"].clone()
        if processor.tokenizer.pad_token_id is not None:
            labels[labels == processor.tokenizer.pad_token_id] = -100
        for i, p_text in enumerate(prompt):
            labels[
                i, : len(processor.tokenizer(p_text, add_special_tokens=False)["input_ids"])
            ] = -100
        inputs["labels"] = labels
        return inputs

    return collate
