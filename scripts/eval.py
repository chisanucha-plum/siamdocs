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


def _md_row(run_name: str, summary: dict[str, Any], perf: dict[str, Any]) -> str:
    ttft = f"{perf['median_ttft_ms']:.1f}" if perf.get("median_ttft_ms") is not None else "—"
    vram = f"{perf['peak_vram_gb']:.2f}" if perf.get("peak_vram_gb") is not None else "—"
    if summary["task"] == "code_grade":
        return (
            f"| **{run_name}** | code_grade | {summary['mode']} | "
            f"MAE {summary['score_mae']:.2f} | QWK {summary['qwk']} | "
            f"{summary['strict_json_validity_pct']:.2f} | {ttft} | {vram} |"
        )
    return (
        f"| **{run_name}** | thai_doc | {summary['mode']} | "
        f"{summary['header_micro_f1_pct']:.2f} | {summary['line_item_f1_pct']:.2f} | "
        f"{summary['strict_json_validity_pct']:.2f} | {ttft} | {vram} |"
    )


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate SiamDoc predictions.")
    p.add_argument("--task", choices=("thai_doc", "code_grade"), default="thai_doc")
    p.add_argument("--config", type=Path, default=Path("configs/llamacpp_rtx5060.yaml"))
    p.add_argument("--split", type=Path, default=Path("data/splits/test.jsonl"))
    p.add_argument("--predictions", type=Path, default=None)
    p.add_argument("--schema", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=Path("outputs/eval/latest"))
    p.add_argument("--mode", choices=("direct_json", "cot_json"), default=None)
    p.add_argument("--run-name", default=None)
    a = p.parse_args()

    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    default_schema = (
        "configs/schema_doc.json" if a.task == "thai_doc" else "configs/schema_code_grade.json"
    )
    schema = json.loads((a.schema or Path(default_schema)).read_text(encoding="utf-8"))
    mode = a.mode or (
        "cot_json" if a.task == "code_grade" else cfg["decoding"].get("mode", "direct_json")
    )
    run_name = a.run_name or a.out_dir.name
    a.out_dir.mkdir(parents=True, exist_ok=True)

    if a.predictions is not None:
        preds = load_jsonl(a.predictions)
        perf: dict[str, Any] = {
            "median_ttft_ms": None,
            "median_total_ms": None,
            "peak_vram_gb": None,
        }
    else:
        preds, perf = run_llamacpp_inference(load_jsonl(a.split), cfg, task=a.task, schema=schema)
        save_jsonl(preds, a.out_dir / "predictions.jsonl")

    evaluator = evaluate_thai_doc if a.task == "thai_doc" else evaluate_code_grade
    summary, errors = evaluator(preds, schema, mode=mode)
    summary.update(performance=perf, run_name=run_name)

    (a.out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    save_jsonl(errors, a.out_dir / "error_cases.jsonl")
    row = _md_row(run_name, summary, perf)
    (a.out_dir / "benchmark_row.md").write_text(row + "\n", encoding="utf-8")
    print(row)


if __name__ == "__main__":
    main()
