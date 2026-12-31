"""Dataset and target formatter for Qwen3-VL QLoRA distillation."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from PIL import Image

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)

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


def format_target(record: dict[str, Any], mode: str = "direct_json") -> str:
    """Build assistant target string from a filtered distillation record."""
    parsed = record.get("parsed_json")
    if parsed is None:
        raise ValueError(f"Record {record.get('doc_id')} is missing 'parsed_json'.")
    json_str = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"))
    if mode == "direct_json":
        return json_str
    if mode == "cot_json":
        raw = record.get("raw_output", "")
        m = _THINK_RE.search(raw)
        think_text = m.group(1).strip() if m else ""
        return f"<think>\n{think_text}\n</think>\n<json>\n{json_str}\n</json>"
    raise ValueError(f"Unsupported mode: {mode}")


def load_distilled_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


class SiamDocVLDataset:
    """Lazy image-loading dataset returning chat messages for Qwen3-VL processors."""

    def __init__(self, jsonl_path: Path, mode: str = "direct_json") -> None:
        self.records = load_distilled_records(jsonl_path)
        self.mode = mode
        self.system_prompt = SYSTEM_COT if mode == "cot_json" else SYSTEM_DIRECT

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        image = Image.open(rec["image_path"]).convert("RGB")
        target = format_target(rec, mode=self.mode)
        messages = [
            {"role": "system", "content": [{"type": "text", "text": self.system_prompt}]},
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": USER_PROMPT},
                ],
            },
            {"role": "assistant", "content": [{"type": "text", "text": target}]},
        ]
        return {"doc_id": rec.get("doc_id"), "image": image, "messages": messages}


def make_qwen3vl_collator(processor: Any, max_seq_length: int = 4096):
    """Build a collator that masks prompt tokens with -100 so loss applies only to assistant output."""

    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        full_texts = [
            processor.apply_chat_template(ex["messages"], tokenize=False, add_generation_prompt=False)
            for ex in batch
        ]
        prompt_texts = [
            processor.apply_chat_template(ex["messages"][:-1], tokenize=False, add_generation_prompt=True)
            for ex in batch
        ]
        images = [ex["image"] for ex in batch]

        model_inputs = processor(
            text=full_texts,
            images=images,
            padding=True,
            truncation=True,
            max_length=max_seq_length,
            return_tensors="pt",
        )
        labels = model_inputs["input_ids"].clone()
        pad_id = processor.tokenizer.pad_token_id
        if pad_id is not None:
            labels[labels == pad_id] = -100

        for idx, p_text in enumerate(prompt_texts):
            p_ids = processor.tokenizer(p_text, add_special_tokens=False)["input_ids"]
            labels[idx, : len(p_ids)] = -100

        model_inputs["labels"] = labels
        return model_inputs

    return collate
