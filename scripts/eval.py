"""Evaluation CLI for thai_doc or code_grade (offline predictions or live llama-server)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from siamdoc.bench import run_llamacpp_inference
from siamdoc.io import load_jsonl, save_jsonl
from siamdoc.metrics import evaluate_code_grade, evaluate_thai_doc


def _format_markdown_row(run_name: str, summary: dict[str, Any], perf: dict[str, Any]) -> str:
    ttft_text = f"{perf['median_ttft_ms']:.1f}" if perf.get("median_ttft_ms") is not None else "—"
    vram_text = f"{perf['peak_vram_gb']:.2f}" if perf.get("peak_vram_gb") is not None else "—"

    if summary["task"] == "code_grade":
        return (
            f"| **{run_name}** | code_grade | {summary['mode']} | "
            f"MAE {summary['score_mae']:.2f} | QWK {summary['qwk']} | "
            f"{summary['strict_json_validity_pct']:.2f} | {ttft_text} | {vram_text} |"
        )
    return (
        f"| **{run_name}** | thai_doc | {summary['mode']} | "
        f"{summary['header_micro_f1_pct']:.2f} | {summary['line_item_f1_pct']:.2f} | "
        f"{summary['strict_json_validity_pct']:.2f} | {ttft_text} | {vram_text} |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SiamDoc predictions.")
    parser.add_argument("--task", choices=("thai_doc", "code_grade"), default="thai_doc")
    parser.add_argument("--config", type=Path, default=Path("configs/llamacpp_rtx5060.yaml"))
    parser.add_argument("--split", type=Path, default=Path("data/splits/test.jsonl"))
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--schema", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/eval/latest"))
    parser.add_argument("--mode", choices=("direct_json", "cot_json"), default=None)
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if args.schema is not None:
        schema_path = args.schema
    elif args.task == "thai_doc":
        schema_path = Path("configs/schema_doc.json")
    else:
        schema_path = Path("configs/schema_code_grade.json")

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    if args.mode is not None:
        mode = args.mode
    elif args.task == "code_grade":
        mode = "cot_json"
    else:
        mode = config["decoding"].get("mode", "direct_json")

    run_name = args.run_name or args.out_dir.name
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.predictions is not None:
        predictions = load_jsonl(args.predictions)
        perf_summary: dict[str, Any] = {
            "median_ttft_ms": None,
            "median_total_ms": None,
            "peak_vram_gb": None,
        }
    else:
        test_records = load_jsonl(args.split)
        predictions, perf_summary = run_llamacpp_inference(
            test_records, config, task=args.task, schema=schema
        )
        save_jsonl(predictions, args.out_dir / "predictions.jsonl")

    evaluator = evaluate_thai_doc if args.task == "thai_doc" else evaluate_code_grade
    summary, error_cases = evaluator(predictions, schema, mode=mode)
    summary["performance"] = perf_summary
    summary["run_name"] = run_name

    summary_path = args.out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    save_jsonl(error_cases, args.out_dir / "error_cases.jsonl")

    markdown_row = _format_markdown_row(run_name, summary, perf_summary)
    (args.out_dir / "benchmark_row.md").write_text(markdown_row + "\n", encoding="utf-8")
    print(markdown_row)


if __name__ == "__main__":
    main()
