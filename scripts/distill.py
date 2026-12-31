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


def _build_user_content(
    record: dict[str, Any], task: str, prompt_text: str
) -> list[dict[str, Any]]:
    if task == "code_grade":
        routed = route_submission(record)
        content: list[dict[str, Any]] = [{"type": "text", "text": routed["text"]}]
        for image_path in routed["image_paths"]:
            content.append(
                {"type": "image_url", "image_url": {"url": encode_image_data_url(image_path)}}
            )
        return content

    image_path = Path(record["image_path"])
    return [
        {"type": "text", "text": prompt_text},
        {"type": "image_url", "image_url": {"url": encode_image_data_url(image_path)}},
    ]


def _validate_teacher_output(
    raw_output: str, schema: dict[str, Any], filter_cfg: dict[str, Any], task: str
) -> tuple[list[str], list[str]]:
    require_think = bool(filter_cfg.get("require_think_block", True))
    if task == "code_grade":
        _, reasons, warnings = check_code_grade(
            raw_output,
            schema,
            score_tolerance=float(filter_cfg.get("score_tolerance", 0.01)),
            pass_ratio=float(filter_cfg.get("pass_ratio", 0.80)),
            partial_ratio=float(filter_cfg.get("partial_ratio", 0.40)),
            require_think_block=require_think,
        )
    else:
        _, reasons, warnings = check_thai_doc(
            raw_output,
            schema,
            arithmetic_tolerance=float(filter_cfg.get("arithmetic_tolerance", 0.05)),
            min_year=int(filter_cfg.get("min_year", 2015)),
            check_tax_id_checksum=bool(filter_cfg.get("check_tax_id_checksum", True)),
            require_think_block=require_think,
        )
    return reasons, warnings


async def _distill_one(
    client: Any,
    semaphore: asyncio.Semaphore,
    record: dict[str, Any],
    config: dict[str, Any],
    schema: dict[str, Any],
    task: str,
) -> dict[str, Any]:
    if task == "thai_doc" and not Path(record["image_path"]).exists():
        return {
            **record,
            "task": task,
            "raw_output": "",
            "accepted": False,
            "attempts": 0,
            "rejection_reasons": ["image_not_found"],
        }

    teacher_cfg = config["teacher"]
    sampling_cfg = config["sampling"]
    filter_cfg = config["filtering"]
    prompts = config["prompts"]

    user_content = _build_user_content(record, task, prompts["user"])
    temperatures = [
        sampling_cfg["initial_temperature"],
        *sampling_cfg.get("retry_temperatures", []),
    ]
    max_attempts = 1 + int(sampling_cfg.get("max_retries", 0))
    last_raw = ""
    last_reasons: list[str] = []

    async with semaphore:
        for attempt_index in range(max_attempts):
            temp_index = min(attempt_index, len(temperatures) - 1)
            temperature = float(temperatures[temp_index])
            response = await client.chat.completions.create(
                model=teacher_cfg["model_name"],
                temperature=temperature,
                top_p=float(sampling_cfg.get("top_p", 0.9)),
                max_tokens=int(teacher_cfg.get("max_tokens", 2048)),
                messages=[
                    {"role": "system", "content": prompts["system"]},
                    {"role": "user", "content": user_content},
                ],
            )
            last_raw = response.choices[0].message.content or ""
            last_reasons, warnings = _validate_teacher_output(last_raw, schema, filter_cfg, task)
            if not last_reasons:
                return {
                    **record,
                    "task": task,
                    "raw_output": last_raw,
                    "accepted": True,
                    "attempts": attempt_index + 1,
                    "warnings": warnings,
                }

    return {
        **record,
        "task": task,
        "raw_output": last_raw,
        "accepted": False,
        "attempts": max_attempts,
        "rejection_reasons": last_reasons,
    }


async def run_distillation(config_path: Path, split_path: Path, out_path: Path, task: str) -> None:
    from openai import AsyncOpenAI

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    schema = json.loads(Path(config["filtering"]["schema_path"]).read_text(encoding="utf-8"))
    teacher_cfg = config["teacher"]

    client = AsyncOpenAI(
        base_url=os.environ.get("TEACHER_BASE_URL", teacher_cfg["base_url"]),
        api_key=os.environ.get(teacher_cfg.get("api_key_env", "TEACHER_API_KEY"), "EMPTY"),
        timeout=float(teacher_cfg.get("timeout_s", 120)),
    )
    semaphore = asyncio.Semaphore(int(teacher_cfg.get("concurrency", 4)))
    records = load_jsonl(split_path)
    tasks = [_distill_one(client, semaphore, record, config, schema, task) for record in records]
    results = list(await asyncio.gather(*tasks))

    save_jsonl(results, out_path)
    accepted_count = sum(1 for result in results if result["accepted"])
    print(f"Distilled [{task}]: {accepted_count}/{len(results)} accepted -> {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 30B teacher distillation.")
    parser.add_argument("--task", choices=("thai_doc", "code_grade"), default="thai_doc")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    asyncio.run(run_distillation(args.config, args.split, args.out, args.task))


if __name__ == "__main__":
    main()
