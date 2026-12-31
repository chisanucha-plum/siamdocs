"""Dataset and assistant-masked collator for Qwen3-VL QLoRA distillation.

Refs:
  - Hugging Face `AutoProcessor` / `AutoModelForImageTextToText` API (`min_pixels`/`max_pixels`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from PIL import Image

from common import SYSTEM_COT, SYSTEM_DIRECT, THINK_RE, USER_PROMPT, load_jsonl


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


class SiamDocVLDataset:
    def __init__(self, jsonl_path: Path, mode: str = "direct_json") -> None:
        self.records = load_jsonl(jsonl_path)
        self.mode = mode
        self.system_prompt = SYSTEM_COT if mode == "cot_json" else SYSTEM_DIRECT

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        messages = [
            {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": USER_PROMPT}]},
            {"role": "assistant", "content": [{"type": "text", "text": format_target(rec, self.mode)}]},
        ]
        return {"doc_id": rec.get("doc_id"), "image": Image.open(rec["image_path"]).convert("RGB"), "messages": messages}


def make_qwen3vl_collator(processor: Any, max_seq_length: int = 4096):
    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        full_texts = [processor.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=False) for ex in batch]
        prompt_texts = [processor.apply_chat_template(ex["messages"][:-1], tokenize=False, add_generation_prompt=True) for ex in batch]
        inputs = processor(
            text=full_texts,
            images=[ex["image"] for ex in batch],
            padding=True,
            truncation=True,
            max_length=max_seq_length,
            return_tensors="pt",
        )
        labels = inputs["input_ids"].clone()
        if processor.tokenizer.pad_token_id is not None:
            labels[labels == processor.tokenizer.pad_token_id] = -100
        for i, p_text in enumerate(prompt_texts):
            labels[i, : len(processor.tokenizer(p_text, add_special_tokens=False)["input_ids"])] = -100
        inputs["labels"] = labels
        return inputs

    return collate
