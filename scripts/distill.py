"""Async batch distillation from Muse Glimmer 1.5 (30B) for thai_doc or code_grade."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from typing import Any

import yaml

from siamdoc.dataset import route_submission
from siamdoc.filters import check_code_grade, check_thai_doc
from siamdoc.io import encode_image_data_url, load_jsonl, save_jsonl


async def _distill_one(
    client: Any,
    sem: asyncio.Semaphore,
    record: dict[str, Any],
    cfg: dict[str, Any],
    schema: dict[str, Any],
    task: str,
) -> dict[str, Any]:
    t_cfg, s_cfg, f_cfg, prompts = cfg["teacher"], cfg["sampling"], cfg["filtering"], cfg["prompts"]
    if task == "code_grade":
        routed = route_submission(record)
        user_content = [{"type": "text", "text": routed["text"]}] + [
            {"type": "image_url", "image_url": {"url": encode_image_data_url(p)}}
            for p in routed["image_paths"]
        ]
    else:
        img_path = Path(record["image_path"])
        if not img_path.exists():
            return {
                **record,
                "raw_output": "",
                "accepted": False,
                "attempts": 0,
                "rejection_reasons": ["image_not_found"],
            }
        user_content = [
            {"type": "text", "text": prompts["user"]},
            {"type": "image_url", "image_url": {"url": encode_image_data_url(img_path)}},
        ]

    temps = [s_cfg["initial_temperature"], *s_cfg.get("retry_temperatures", [])]
    max_attempts = 1 + int(s_cfg.get("max_retries", 0))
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
                    {"role": "user", "content": user_content},
                ],
            )
            last_raw = resp.choices[0].message.content or ""
            if task == "code_grade":
                _, reasons, warnings = check_code_grade(
                    last_raw,
                    schema,
                    score_tolerance=float(f_cfg.get("score_tolerance", 0.01)),
                    pass_ratio=float(f_cfg.get("pass_ratio", 0.80)),
                    partial_ratio=float(f_cfg.get("partial_ratio", 0.40)),
                    require_think_block=bool(f_cfg.get("require_think_block", True)),
                )
            else:
                _, reasons, warnings = check_thai_doc(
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
                    "task": task,
                    "raw_output": last_raw,
                    "accepted": True,
                    "attempts": i + 1,
                    "warnings": warnings,
                }

    return {
        **record,
        "task": task,
        "raw_output": last_raw,
        "accepted": False,
        "attempts": max_attempts,
        "rejection_reasons": reasons,
    }


async def run(config_path: Path, split_path: Path, out_path: Path, task: str) -> None:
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
        *[_distill_one(client, sem, r, cfg, schema, task) for r in load_jsonl(split_path)]
    )
    save_jsonl(list(results), out_path)
    n_ok = sum(r["accepted"] for r in results)
    print(f"Distilled [{task}]: {n_ok}/{len(results)} accepted -> {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Run 30B teacher distillation.")
    p.add_argument("--task", choices=("thai_doc", "code_grade"), default="thai_doc")
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--split", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    asyncio.run(run(a.config, a.split, a.out, a.task))


if __name__ == "__main__":
    main()
