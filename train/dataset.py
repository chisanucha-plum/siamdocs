"""Dataset and assistant-masked collator for Qwen3-VL QLoRA (thai_doc + code_grade).

Refs:
  - Hugging Face `AutoProcessor` / `AutoModelForImageTextToText` API (`min_pixels`/`max_pixels`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from common import (
    SYSTEM_CODE_GRADE_COT,
    SYSTEM_CODE_GRADE_DIRECT,
    SYSTEM_COT,
    SYSTEM_DIRECT,
    THINK_RE,
    USER_PROMPT,
    load_jsonl,
)
from data.scripts.code_grade_input import build_submission_input


def format_target(record: dict[str, Any], mode: str = "direct_json") -> str:
    parsed = record.get("parsed_json")
    if parsed is None:
        raise ValueError(f"Record {record.get('doc_id')} is missing 'parsed_json'.")
    json_str = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
    if mode == "direct_json":
        return json_str
    if mode == "cot_json":
        m = THINK_RE.search(record.get("raw_output", ""))
        return f"<think>\n{m[1].strip() if m else ''}\n</think>\n<json>\n{json_str}\n</json>"
    raise ValueError(f"Unsupported mode: {mode}")


def _prompts_for_task(task: str, mode: str) -> str:
    if task == "code_grade":
        return SYSTEM_CODE_GRADE_COT if mode == "cot_json" else SYSTEM_CODE_GRADE_DIRECT
    return SYSTEM_COT if mode == "cot_json" else SYSTEM_DIRECT


class SiamDocVLDataset:
    def __init__(self, jsonl_path: Path, mode: str = "direct_json") -> None:
        self.records = load_jsonl(jsonl_path)
        self.mode = mode

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        task = rec.get("task", "thai_doc")
        rec_mode = rec.get("mode", self.mode)
        system_prompt = _prompts_for_task(task, rec_mode)

        if task == "code_grade":
            routed = build_submission_input(rec)
            images = [Image.open(p).convert("RGB") for p in routed["image_paths"]]
            user_content = [{"type": "image"} for _ in images] + [
                {"type": "text", "text": routed["text"]}
            ]
        else:
            images = [Image.open(rec["image_path"]).convert("RGB")]
            user_content = [{"type": "image"}, {"type": "text", "text": USER_PROMPT}]

        messages = [
            {"role": "system", "content": [{"type": "text", "text": system_prompt}]},
            {"role": "user", "content": user_content},
            {
                "role": "assistant",
                "content": [{"type": "text", "text": format_target(rec, rec_mode)}],
            },
        ]
        return {
            "doc_id": rec.get("doc_id") or rec.get("submission_id"),
            "images": images,
            "messages": messages,
        }


def make_qwen3vl_collator(processor: Any, max_seq_length: int = 4096):
    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        full_texts = [
            processor.apply_chat_template(
                ex["messages"], tokenize=False, add_generation_prompt=False
            )
            for ex in batch
        ]
        prompt_texts = [
            processor.apply_chat_template(
                ex["messages"][:-1], tokenize=False, add_generation_prompt=True
            )
            for ex in batch
        ]
        flat_images = [img for ex in batch for img in ex["images"]]
        inputs = processor(
            text=full_texts,
            images=flat_images if flat_images else None,
            padding=True,
            truncation=True,
            max_length=max_seq_length,
            return_tensors="pt",
        )
        labels = inputs["input_ids"].clone()
        if processor.tokenizer.pad_token_id is not None:
            labels[labels == processor.tokenizer.pad_token_id] = -100
        for i, p_text in enumerate(prompt_texts):
            labels[
                i, : len(processor.tokenizer(p_text, add_special_tokens=False)["input_ids"])
            ] = -100
        inputs["labels"] = labels
        return inputs

    return collate
