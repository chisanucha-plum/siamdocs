"""Hybrid input router and multi-task Qwen3-VL dataset with assistant-only loss masking."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from siamdoc.io import THINK_TAG_RE, get_prompts, load_jsonl

CODE_EXTENSIONS = frozenset(
    {".py", ".c", ".cpp", ".h", ".hpp", ".java", ".js", ".ts", ".sql", ".txt", ".md"}
)
IMAGE_EXTENSIONS = frozenset({".png", ".jpg", ".jpeg", ".webp"})


def _extract_pdf_text(pdf_path: Path) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "Install `pypdf` to extract embedded text from PDF submissions."
        ) from exc

    reader = PdfReader(str(pdf_path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(pages).strip()


def route_submission(record: dict[str, Any]) -> dict[str, Any]:
    """Route code_grade submissions: keep source code as text, screenshots as images."""
    _, base_user_prompt = get_prompts("code_grade", "cot_json")
    text_sections: list[str] = []
    image_paths: list[Path] = []
    has_pdf = False
    has_text = bool(record.get("code_text"))

    for key, label in (
        ("assignment_prompt", "Assignment"),
        ("rubric", "Rubric"),
        ("code_text", "Source Code"),
    ):
        if record.get(key):
            text_sections.append(f"{label}:\n{record[key]}")

    if record.get("code_path"):
        code_path = Path(record["code_path"])
        extension = code_path.suffix.lower()
        if extension == ".pdf":
            has_pdf = True
            pdf_text = _extract_pdf_text(code_path)
            text_sections.append(f"PDF Extracted Text ({code_path.name}):\n{pdf_text}")
        elif extension in CODE_EXTENSIONS:
            has_text = True
            source_code = code_path.read_text(encoding="utf-8")
            text_sections.append(f"Source Code ({code_path.name}):\n{source_code}")
        elif extension in IMAGE_EXTENSIONS:
            image_paths.append(code_path)
        else:
            raise ValueError(f"Unsupported code_path extension: {extension}")

    for image_key in ("screenshot_path", "image_path"):
        if record.get(image_key):
            image_path = Path(record[image_key])
            if image_path not in image_paths:
                image_paths.append(image_path)

    if has_pdf:
        input_kind = "pdf_mixed"
    elif has_text and image_paths:
        input_kind = "code_plus_screenshot"
    elif image_paths:
        input_kind = "screenshot"
    elif has_text:
        input_kind = "code_file"
    else:
        record_id = record.get("doc_id") or record.get("submission_id")
        raise ValueError(f"Record {record_id} has no code or image input.")

    body = "\n\n".join(text_sections)
    full_prompt = f"{base_user_prompt}\n\n{body}".strip() if body else base_user_prompt
    return {"input_kind": input_kind, "text": full_prompt, "image_paths": image_paths}


def format_target(record: dict[str, Any], mode: str = "direct_json") -> str:
    parsed_json = record.get("parsed_json")
    if parsed_json is None:
        record_id = record.get("doc_id") or record.get("submission_id")
        raise ValueError(f"Record {record_id} is missing 'parsed_json'.")

    json_text = json.dumps(parsed_json, ensure_ascii=False, separators=(",", ":"))
    if mode == "direct_json":
        return json_text
    if mode == "cot_json":
        think_match = THINK_TAG_RE.search(record.get("raw_output", ""))
        think_text = think_match[1].strip() if think_match else ""
        return f"<think>\n{think_text}\n</think>\n<json>\n{json_text}\n</json>"
    raise ValueError(f"Unsupported mode: {mode}")


def _find_last_subsequence(sequence: list[int], pattern: list[int]) -> int:
    """Return start index of the last occurrence of pattern in sequence, or -1."""
    if not pattern or len(pattern) > len(sequence):
        return -1
    pattern_length = len(pattern)
    for start in range(len(sequence) - pattern_length, -1, -1):
        if sequence[start : start + pattern_length] == pattern:
            return start
    return -1


def _get_assistant_marker_ids(processor: Any) -> list[int]:
    dummy_messages = [{"role": "user", "content": [{"type": "text", "text": "x"}]}]
    without_prompt = processor.apply_chat_template(
        dummy_messages, tokenize=False, add_generation_prompt=False
    )
    with_prompt = processor.apply_chat_template(
        dummy_messages, tokenize=False, add_generation_prompt=True
    )
    if with_prompt.startswith(without_prompt) and len(with_prompt) > len(without_prompt):
        marker_text = with_prompt[len(without_prompt) :]
    else:
        marker_text = "<|im_start|>assistant\n"
    return list(processor.tokenizer.encode(marker_text, add_special_tokens=False))


class SiamDocDataset:
    def __init__(self, jsonl_path: Path, mode: str = "direct_json") -> None:
        self.records = load_jsonl(jsonl_path)
        self.mode = mode

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        record = self.records[index]
        task = record.get("task", "thai_doc")
        mode = record.get("mode", self.mode)
        system_prompt, user_prompt = get_prompts(task, mode)

        if task == "code_grade":
            routed = route_submission(record)
            images = [Image.open(path).convert("RGB") for path in routed["image_paths"]]
            user_content = [{"type": "image"} for _ in images]
            user_content.append({"type": "text", "text": routed["text"]})
        else:
            images = [Image.open(record["image_path"]).convert("RGB")]
            user_content = [{"type": "image"}, {"type": "text", "text": user_prompt}]

        return {
            "id": record.get("doc_id") or record.get("submission_id"),
            "images": images,
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
                {"role": "user", "content": user_content},
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": format_target(record, mode)}],
                },
            ],
        }


def make_collator(processor: Any, max_seq_length: int = 4096):
    assistant_marker_ids = _get_assistant_marker_ids(processor)

    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        full_texts = [
            processor.apply_chat_template(
                example["messages"], tokenize=False, add_generation_prompt=False
            )
            for example in batch
        ]
        flat_images = [image for example in batch for image in example["images"]]
        # Disable truncation so expanded <|image_pad|> tokens are never sliced mid-image.
        inputs = processor(
            text=full_texts,
            images=flat_images or None,
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        seq_length = inputs["input_ids"].shape[1]
        if seq_length > max_seq_length:
            raise ValueError(
                f"Sequence length {seq_length} exceeds max_seq_length={max_seq_length}. "
                "Lower image.max_pixels or increase data.max_seq_length."
            )

        # Mask padding and everything through the assistant header marker so loss applies
        # strictly to the assistant response tokens (safe for expanded image tokens & padding side).
        labels = inputs["input_ids"].clone()
        pad_token_id = processor.tokenizer.pad_token_id
        if pad_token_id is not None:
            labels[labels == pad_token_id] = -100

        for row_index in range(inputs["input_ids"].shape[0]):
            row_ids = inputs["input_ids"][row_index].tolist()
            marker_start = _find_last_subsequence(row_ids, assistant_marker_ids)
            if marker_start == -1:
                raise ValueError("Assistant header marker not found in tokenized chat sequence.")
            labels[row_index, : marker_start + len(assistant_marker_ids)] = -100

        inputs["labels"] = labels
        return inputs

    return collate
