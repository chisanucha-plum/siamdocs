"""End-to-end SiamDoc evaluation runner (offline predictions or live llama-server)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml

from common import load_jsonl, save_jsonl
from eval.bench_llamacpp import run_llamacpp_inference
from eval.metrics import evaluate_predictions


def _format_markdown_row(run_name: str, summary: dict[str, Any], perf: dict[str, Any]) -> str:
    ttft = f"{perf['median_ttft_ms']:.1f}" if perf.get("median_ttft_ms") is not None else "—"
    vram = f"{perf['peak_vram_gb']:.2f}" if perf.get("peak_vram_gb") is not None else "—"
    return (
        f"| **{run_name}** | — | {summary['mode']} | "
        f"{summary['header_micro_f1_pct']:.2f} | {summary['line_item_f1_pct']:.2f} | "
        f"{summary['strict_json_validity_pct']:.2f} | {ttft} | {vram} |"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate SiamDoc predictions.")
    p.add_argument("--config", type=Path, default=Path("configs/llamacpp_rtx5060.yaml"))
    p.add_argument("--split", type=Path, default=Path("data/splits/test.jsonl"))
    p.add_argument("--predictions", type=Path, default=None)
    p.add_argument("--schema", type=Path, default=Path("configs/schema.json"))
    p.add_argument("--out-dir", type=Path, default=Path("eval/results/latest"))
    p.add_argument("--mode", choices=("direct_json", "cot_json"), default=None)
    p.add_argument("--run-name", default=None)
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    mode = args.mode or cfg["decoding"].get("mode", "direct_json")
    run_name = args.run_name or args.out_dir.name
    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.predictions is not None:
        pred_records = load_jsonl(args.predictions)
        perf: dict[str, Any] = {
            "median_ttft_ms": None,
            "median_total_ms": None,
            "peak_vram_gb": None,
            "use_json_grammar": None,
        }
    else:
        pred_records, perf = run_llamacpp_inference(load_jsonl(args.split), cfg, schema=schema)
        save_jsonl(pred_records, args.out_dir / "predictions.jsonl")

    summary, error_cases = evaluate_predictions(pred_records, schema, mode=mode)
    summary.update(performance=perf, run_name=run_name)

    (args.out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    save_jsonl(error_cases, args.out_dir / "error_cases.jsonl")
    md_row = _format_markdown_row(run_name, summary, perf)
    (args.out_dir / "benchmark_row.md").write_text(md_row + "\n", encoding="utf-8")
    print(md_row)


if __name__ == "__main__":
    main()
