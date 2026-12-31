"""Evaluation metrics for student coding-assignment grading (MAE, RMSE, QWK, Verdict F1).

Uses `sklearn.metrics.cohen_kappa_score(..., weights="quadratic")` for QWK.
"""

from __future__ import annotations

import math
from typing import Any

from sklearn.metrics import cohen_kappa_score, f1_score

from data.scripts.filter_code_grade import check_code_grade_record
from eval.metrics import parse_and_validate


def evaluate_code_grade_predictions(
    records: list[dict[str, Any]],
    schema: dict[str, Any],
    mode: str = "cot_json",
    score_tolerance: float = 0.01,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    n = len(records)
    strict_valid = 0
    arithmetic_ok = 0
    gt_scores: list[float] = []
    pred_scores: list[float] = []
    gt_verdicts: list[str] = []
    pred_verdicts: list[str] = []
    error_cases: list[dict[str, Any]] = []

    for rec in records:
        gt = rec["ground_truth"]
        raw = rec.get("raw_output", "")
        parsed, parse_errors = parse_and_validate(
            raw, schema, mode=mode, require_think=(mode == "cot_json")
        )
        if not parse_errors and parsed is not None:
            strict_valid += 1
            _, gate_errors = check_code_grade_record(
                raw,
                schema,
                score_tolerance=score_tolerance,
                require_think_block=(mode == "cot_json"),
            )
            if not gate_errors:
                arithmetic_ok += 1
            gt_scores.append(float(gt["total_score"]))
            pred_scores.append(float(parsed["total_score"]))
            gt_verdicts.append(gt["verdict"])
            pred_verdicts.append(parsed["verdict"])
        else:
            error_cases.append(
                {
                    "doc_id": rec.get("doc_id") or rec.get("submission_id"),
                    "errors": parse_errors,
                    "raw_output": raw,
                }
            )

    if gt_scores:
        diffs = [p - g for g, p in zip(gt_scores, pred_scores, strict=True)]
        mae = sum(abs(d) for d in diffs) / len(diffs)
        rmse = math.sqrt(sum(d * d for d in diffs) / len(diffs))
        verdict_acc = (
            100.0
            * sum(g == p for g, p in zip(gt_verdicts, pred_verdicts, strict=True))
            / len(gt_verdicts)
        )
        verdict_macro_f1 = 100.0 * float(
            f1_score(gt_verdicts, pred_verdicts, average="macro", zero_division=0)
        )
        qwk: float | None = None
        if len(gt_scores) >= 2 and (len(set(gt_scores)) > 1 or len(set(pred_scores)) > 1):
            g_int = [round(x) for x in gt_scores]
            p_int = [round(x) for x in pred_scores]
            val = float(cohen_kappa_score(g_int, p_int, weights="quadratic"))
            qwk = None if math.isnan(val) else round(val, 4)
    else:
        mae = rmse = verdict_acc = verdict_macro_f1 = 0.0
        qwk = None

    return {
        "num_samples": n,
        "scored_samples": len(gt_scores),
        "mode": mode,
        "strict_json_validity_pct": round(100.0 * strict_valid / n, 2) if n else 0.0,
        "rubric_consistency_pct": round(100.0 * arithmetic_ok / n, 2) if n else 0.0,
        "score_mae": round(mae, 4),
        "score_rmse": round(rmse, 4),
        "qwk": qwk,
        "verdict_accuracy_pct": round(verdict_acc, 2),
        "verdict_macro_f1_pct": round(verdict_macro_f1, 2),
    }, error_cases
