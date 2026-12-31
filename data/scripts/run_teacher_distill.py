"""Async batch distillation runner for Muse Glimmer 1.5 (30B) via OpenAI-compatible API."""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import mimetypes
import os
from pathlib import Path
from typing import Any

import yaml

from data.scripts.filter_distilled import check_distilled_record


def encode_image_data_url(image_path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(str(image_path))
    if not mime_type:
        mime_type = "image/png"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime_type};base64,{b64}"


async def _distill_one(
    client: Any,
    semaphore: asyncio.Semaphore,
    record: dict[str, Any],
    cfg: dict[str, Any],
    schema: dict[str, Any],
) -> dict[str, Any]:
    teacher_cfg = cfg["teacher"]
    sampling_cfg = cfg["sampling"]
    filter_cfg = cfg["filtering"]
    prompts = cfg["prompts"]

    image_path = Path(record["image_path"])
    if not image_path.exists():
        return {
            **record,
            "raw_output": "",
            "accepted": False,
            "attempts": 0,
            "rejection_reasons": ["image_not_found"],
            "warnings": [],
        }

    data_url = encode_image_data_url(image_path)
    temperatures = [sampling_cfg["initial_temperature"]] + list(
        sampling_cfg.get("retry_temperatures", [])
    )
    max_attempts = 1 + int(sampling_cfg.get("max_retries", 0))
    while len(temperatures) < max_attempts:
        temperatures.append(temperatures[-1])

    last_raw = ""
    last_reasons: list[str] = []
    last_warnings: list[str] = []

    async with semaphore:
        for attempt_idx in range(max_attempts):
            temp = float(temperatures[attempt_idx])
            resp = await client.chat.completions.create(
                model=teacher_cfg["model_name"],
                temperature=temp,
                top_p=float(sampling_cfg.get("top_p", 0.9)),
                max_tokens=int(teacher_cfg.get("max_tokens", 2048)),
                messages=[
                    {"role": "system", "content": prompts["system"]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompts["user"]},
                            {"type": "image_url", "image_url": {"url": data_url}},
                        ],
                    },
                ],
            )
            last_raw = resp.choices[0].message.content or ""
            _, last_reasons, last_warnings = check_distilled_record(
                last_raw,
                schema,
                arithmetic_tolerance=float(filter_cfg.get("arithmetic_tolerance", 0.05)),
                min_year=int(filter_cfg.get("min_year", 2015)),
                check_tax_id_checksum=bool(filter_cfg.get("check_tax_id_checksum", True)),
                require_think_block=bool(filter_cfg.get("require_think_block", True)),
            )
            if not last_reasons:
                return {
                    **record,
                    "raw_output": last_raw,
                    "accepted": True,
                    "attempts": attempt_idx + 1,
                    "temperature_used": temp,
                    "rejection_reasons": [],
                    "warnings": last_warnings,
                }

    return {
        **record,
        "raw_output": last_raw,
        "accepted": False,
        "attempts": max_attempts,
        "rejection_reasons": last_reasons,
        "warnings": last_warnings,
    }


async def run_distillation(config_path: Path, split_path: Path, out_path: Path) -> None:
    from openai import AsyncOpenAI

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    schema = json.loads(Path(cfg["filtering"]["schema_path"]).read_text(encoding="utf-8"))
    records = [json.loads(line) for line in split_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    teacher_cfg = cfg["teacher"]
    base_url = os.environ.get("TEACHER_BASE_URL", teacher_cfg["base_url"])
    api_key = os.environ.get(teacher_cfg.get("api_key_env", "TEACHER_API_KEY"), "EMPTY")

    client = AsyncOpenAI(
        base_url=base_url,
        api_key=api_key,
        timeout=float(teacher_cfg.get("timeout_s", 120)),
    )
    semaphore = asyncio.Semaphore(int(teacher_cfg.get("concurrency", 4)))

    tasks = [_distill_one(client, semaphore, rec, cfg, schema) for rec in records]
    results = await asyncio.gather(*tasks)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for res in results:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")

    accepted = sum(1 for r in results if r["accepted"])
    print(f"Distillation complete: {accepted}/{len(results)} passed inline gates -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Distill 30B teacher outputs for SiamDoc.")
    parser.add_argument("--config", type=Path, default=Path("configs/distill_teacher.yaml"))
    parser.add_argument("--split", type=Path, default=Path("data/splits/train.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("data/distilled/teacher_raw.jsonl"))
    args = parser.parse_args()
    asyncio.run(run_distillation(args.config, args.split, args.out))


if __name__ == "__main__":
    main()
