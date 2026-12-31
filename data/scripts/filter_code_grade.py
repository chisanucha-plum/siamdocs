"""Rejection sampling filter for 30B teacher coding-assignment grading outputs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from common import FATAL_PARSE_PREFIXES, load_jsonl, save_jsonl
from eval.metrics import parse_and_validate


def expected_verdict(
    total: float, max_total: float, pass_ratio: float = 0.80, partial_ratio: float = 0.40
) -> str:
    ratio = total / max_total if max_total > 0 else 0.0
    if ratio >= pass_ratio:
        return "pass"
    return "partial" if ratio >= partial_ratio else "fail"


def check_code_grade_record(
    raw_output: str,
    schema: dict[str, Any],
    *,
    score_tolerance: float = 0.01,
    pass_ratio: float = 0.80,
    partial_ratio: float = 0.40,
    require_think_block: bool = True,
) -> tuple[dict[str, Any] | None, list[str]]:
    parsed, reasons = parse_and_validate(
        raw_output,
        schema,
        mode="cot_json" if require_think_block else "direct_json",
        require_think=require_think_block,
    )
    if parsed is None or any(r.startswith(FATAL_PARSE_PREFIXES) for r in reasons):
        return parsed, reasons

    criteria = parsed["criteria"]
    for idx, c in enumerate(criteria):
        if c["score"] < 0 or c["score"] > c["max_score"] + score_tolerance:
            reasons.append(f"criterion_score_out_of_bounds:{idx}")

    if abs(sum(c["score"] for c in criteria) - parsed["total_score"]) > score_tolerance:
        reasons.append("total_score_sum_mismatch")
    if abs(sum(c["max_score"] for c in criteria) - parsed["max_total_score"]) > score_tolerance:
        reasons.append("max_total_score_sum_mismatch")

    want = expected_verdict(
        parsed["total_score"], parsed["max_total_score"], pass_ratio, partial_ratio
    )
    if parsed["verdict"] != want:
        reasons.append(f"verdict_mismatch:{parsed['verdict']}!={want}")

    return parsed, reasons


def filter_code_grade_file(
    input_path: Path,
    schema_path: Path,
    out_path: Path,
    stats_path: Path,
    *,
    score_tolerance: float = 0.01,
    pass_ratio: float = 0.80,
    partial_ratio: float = 0.40,
    require_think_block: bool = True,
) -> dict[str, Any]:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    records = load_jsonl(input_path)
    counts: Counter[str] = Counter()
    accepted: list[dict[str, Any]] = []

    for rec in records:
        parsed, reasons = check_code_grade_record(
            rec.get("raw_output", ""),
            schema,
            score_tolerance=score_tolerance,
            pass_ratio=pass_ratio,
            partial_ratio=partial_ratio,
            require_think_block=require_think_block,
        )
        if reasons:
            counts.update(r.split(":")[0] for r in reasons)
        else:
            accepted.append({**rec, "parsed_json": parsed})

    save_jsonl(accepted, out_path)
    total = len(records)
    stats = {
        "total": total,
        "accepted": len(accepted),
        "rejected": total - len(accepted),
        "pass_rate_pct": round(100.0 * len(accepted) / total, 2) if total else 0.0,
        "rejection_counts": dict(counts),
    }
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description="Filter distilled coding-grading teacher outputs.")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--schema", type=Path, default=Path("configs/schema_code_grade.json"))
    p.add_argument("--out", type=Path, default=Path("data/distilled/code_grade_filtered.jsonl"))
    p.add_argument(
        "--stats", type=Path, default=Path("data/distilled/code_grade_rejection_stats.json")
    )
    p.add_argument("--tolerance", type=float, default=0.01)
    p.add_argument("--no-require-think", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            filter_code_grade_file(
                a.input,
                a.schema,
                a.out,
                a.stats,
                score_tolerance=a.tolerance,
                require_think_block=not a.no_require_think,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
