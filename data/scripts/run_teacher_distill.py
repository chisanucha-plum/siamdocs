"""Async batch distillation runner for Muse Glimmer 1.5 (30B) via OpenAI-compatible API."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

import yaml

from common import encode_image_data_url, load_jsonl, save_jsonl
from data.scripts.filter_distilled import check_distilled_record


async def _distill_one(
    client: Any,
    sem: asyncio.Semaphore,
    record: dict[str, Any],
    cfg: dict[str, Any],
    schema: dict[str, Any],
) -> dict[str, Any]:
    img_path = Path(record["image_path"])
    if not img_path.exists():
        return {
            **record,
            "raw_output": "",
            "accepted": False,
            "attempts": 0,
            "rejection_reasons": ["image_not_found"],
            "warnings": [],
        }

    t_cfg, s_cfg, f_cfg, prompts = cfg["teacher"], cfg["sampling"], cfg["filtering"], cfg["prompts"]
    temps = [s_cfg["initial_temperature"], *s_cfg.get("retry_temperatures", [])]
    max_attempts = 1 + int(s_cfg.get("max_retries", 0))
    data_url = encode_image_data_url(img_path)
    last_raw, reasons, warnings = "", [], []

    async with sem:
        for i in range(max_attempts):
            temp = float(temps[min(i, len(temps) - 1)])
            resp = await client.chat.completions.create(
                model=t_cfg["model_name"],
                temperature=temp,
                top_p=float(s_cfg.get("top_p", 0.9)),
                max_tokens=int(t_cfg.get("max_tokens", 2048)),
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
            _, reasons, warnings = check_distilled_record(
                last_raw,
                schema,
                arithmetic_tolerance=float(f_cfg.get("arithmetic_tolerance", 0.05)),
                min_year=int(f_cfg.get("min_year", 2015)),
                check_tax_id_checksum=bool(f_cfg.get("check_tax_id_checksum", True)),
                require_think_block=bool(f_cfg.get("require_think_block", True)),
            )
            if not reasons:
                return {
                    **record,
                    "raw_output": last_raw,
                    "accepted": True,
                    "attempts": i + 1,
                    "temperature_used": temp,
                    "rejection_reasons": [],
                    "warnings": warnings,
                }

    return {
        **record,
        "raw_output": last_raw,
        "accepted": False,
        "attempts": max_attempts,
        "rejection_reasons": reasons,
        "warnings": warnings,
    }


async def run_distillation(config_path: Path, split_path: Path, out_path: Path) -> None:
    from openai import AsyncOpenAI

    cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    schema = json.loads(Path(cfg["filtering"]["schema_path"]).read_text(encoding="utf-8"))
    t_cfg = cfg["teacher"]
    client = AsyncOpenAI(
        base_url=os.environ.get("TEACHER_BASE_URL", t_cfg["base_url"]),
        api_key=os.environ.get(t_cfg.get("api_key_env", "TEACHER_API_KEY"), "EMPTY"),
        timeout=float(t_cfg.get("timeout_s", 120)),
    )
    sem = asyncio.Semaphore(int(t_cfg.get("concurrency", 4)))
    results = await asyncio.gather(
        *[_distill_one(client, sem, r, cfg, schema) for r in load_jsonl(split_path)]
    )
    save_jsonl(list(results), out_path)
    accepted = sum(r["accepted"] for r in results)
    print(f"Distillation complete: {accepted}/{len(results)} accepted -> {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Distill 30B teacher outputs for SiamDoc.")
    p.add_argument("--config", type=Path, default=Path("configs/distill_teacher.yaml"))
    p.add_argument("--split", type=Path, default=Path("data/splits/train.jsonl"))
    p.add_argument("--out", type=Path, default=Path("data/distilled/teacher_raw.jsonl"))
    a = p.parse_args()
    asyncio.run(run_distillation(a.config, a.split, a.out))


if __name__ == "__main__":
    main()
