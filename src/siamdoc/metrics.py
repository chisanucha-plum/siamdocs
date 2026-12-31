"""Evaluation metrics for thai_doc (F1, Hungarian matching) and code_grade (MAE, RMSE, QWK).

Refs:
  - SciPy `scipy.optimize.linear_sum_assignment`: https://docs.scipy.org/
  - scikit-learn `cohen_kappa_score(..., weights="quadratic")` & `f1_score`
"""

from __future__ import annotations

import math
from decimal import Decimal
from difflib import SequenceMatcher
from typing import Any

from scipy.optimize import linear_sum_assignment
from sklearn.metrics import cohen_kappa_score, f1_score

from siamdoc.filters import check_code_grade, parse_and_validate
from siamdoc.normalizer import normalize_document

HEADER_FIELDS = (
    "doc_type",
    "doc_number",
    "issue_date",
    "seller_name",
    "seller_tax_id",
    "buyer_name",
    "buyer_tax_id",
    "currency",
    "subtotal",
    "vat_amount",
    "grand_total",
)
LINE_ITEM_FIELDS = ("description", "quantity", "unit_price", "amount")
NUMERIC_FIELDS = frozenset(
    {"subtotal", "vat_amount", "grand_total", "quantity", "unit_price", "amount"}
)


def _values_match(
    expected_value: Any, predicted_value: Any, field_name: str, tolerance: Decimal
) -> bool:
    if expected_value is None or predicted_value is None:
        return expected_value is None and predicted_value is None
    if (
        field_name in NUMERIC_FIELDS
        and isinstance(expected_value, Decimal)
        and isinstance(predicted_value, Decimal)
    ):
        return abs(expected_value - predicted_value) <= tolerance
    return expected_value == predicted_value


def _update_counts(
    counts: dict[str, int],
    expected_value: Any,
    predicted_value: Any,
    field_name: str,
    tolerance: Decimal,
) -> None:
    expected_empty = expected_value is None or expected_value == ""
    predicted_empty = predicted_value is None or predicted_value == ""
    if expected_empty and predicted_empty:
        return

    if (
        not expected_empty
        and not predicted_empty
        and _values_match(expected_value, predicted_value, field_name, tolerance)
    ):
        counts["tp"] += 1
    else:
        if not predicted_empty:
            counts["fp"] += 1
        if not expected_empty:
            counts["fn"] += 1


def _compute_prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def _count_non_empty_fields(item: dict[str, Any]) -> int:
    return sum(1 for field_name in LINE_ITEM_FIELDS if item.get(field_name) not in (None, ""))


def _line_item_similarity(
    expected_item: dict[str, Any], predicted_item: dict[str, Any], tolerance: Decimal
) -> float:
    description_similarity = SequenceMatcher(
        None,
        expected_item.get("description", ""),
        predicted_item.get("description", ""),
    ).ratio()
    amount_matches = _values_match(
        expected_item.get("amount"), predicted_item.get("amount"), "amount", tolerance
    )
    amount_score = 1.0 if amount_matches else 0.0
    return 0.6 * description_similarity + 0.4 * amount_score


def score_line_items(
    ground_truths: list[dict[str, Any]],
    predictions: list[dict[str, Any] | None],
    num_tol: Decimal = Decimal("0.01"),
    *,
    normalized: bool = False,
) -> dict[str, float]:
    counts = {"tp": 0, "fp": 0, "fn": 0}
    for ground_truth_raw, prediction_raw in zip(ground_truths, predictions, strict=True):
        expected_doc = ground_truth_raw if normalized else normalize_document(ground_truth_raw)
        if prediction_raw is None:
            predicted_items: list[dict[str, Any]] = []
        else:
            predicted_doc = prediction_raw if normalized else normalize_document(prediction_raw)
            predicted_items = predicted_doc["line_items"]
        expected_items = expected_doc["line_items"]

        if not expected_items or not predicted_items:
            counts["fp"] += sum(_count_non_empty_fields(item) for item in predicted_items)
            counts["fn"] += sum(_count_non_empty_fields(item) for item in expected_items)
            continue

        cost_matrix = [
            [
                1.0 - _line_item_similarity(exp_item, pred_item, num_tol)
                for pred_item in predicted_items
            ]
            for exp_item in expected_items
        ]
        row_indices, col_indices = linear_sum_assignment(cost_matrix)
        matched_expected = set(row_indices.tolist())
        matched_predicted = set(col_indices.tolist())

        for row_idx, col_idx in zip(row_indices, col_indices, strict=True):
            for field_name in LINE_ITEM_FIELDS:
                _update_counts(
                    counts,
                    expected_items[row_idx].get(field_name),
                    predicted_items[col_idx].get(field_name),
                    field_name,
                    num_tol,
                )

        for idx, item in enumerate(expected_items):
            if idx not in matched_expected:
                counts["fn"] += _count_non_empty_fields(item)
        for idx, item in enumerate(predicted_items):
            if idx not in matched_predicted:
                counts["fp"] += _count_non_empty_fields(item)

    return _compute_prf(counts["tp"], counts["fp"], counts["fn"])


def evaluate_thai_doc(
    records: list[dict[str, Any]],
    schema: dict[str, Any],
    mode: str = "direct_json",
    num_tol: float = 0.01,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    tolerance = Decimal(str(num_tol))
    ground_truths: list[dict[str, Any]] = []
    predictions: list[dict[str, Any] | None] = []
    error_cases: list[dict[str, Any]] = []
    strict_valid_count = 0

    for record in records:
        raw_output = record.get("raw_output", "")
        parsed, parse_errors = parse_and_validate(
            raw_output, schema, mode=mode, require_think=(mode == "cot_json")
        )
        ground_truths.append(normalize_document(record["ground_truth"]))

        if not parse_errors and parsed is not None:
            strict_valid_count += 1
            predictions.append(normalize_document(parsed))
        else:
            has_syntax_error = any(err.startswith("invalid_json") for err in parse_errors)
            usable = parsed is not None and not has_syntax_error
            predictions.append(normalize_document(parsed) if usable else None)
            error_cases.append(
                {
                    "doc_id": record.get("doc_id"),
                    "errors": parse_errors,
                    "raw_output": raw_output,
                }
            )

    per_field_counts = {field: {"tp": 0, "fp": 0, "fn": 0} for field in HEADER_FIELDS}
    for expected_doc, predicted_doc in zip(ground_truths, predictions, strict=True):
        for field_name in HEADER_FIELDS:
            predicted_value = predicted_doc.get(field_name) if predicted_doc else None
            _update_counts(
                per_field_counts[field_name],
                expected_doc.get(field_name),
                predicted_value,
                field_name,
                tolerance,
            )

    per_field_metrics = {
        field: _compute_prf(counts["tp"], counts["fp"], counts["fn"])
        for field, counts in per_field_counts.items()
    }
    total_tp = sum(counts["tp"] for counts in per_field_counts.values())
    total_fp = sum(counts["fp"] for counts in per_field_counts.values())
    total_fn = sum(counts["fn"] for counts in per_field_counts.values())
    micro_metrics = _compute_prf(total_tp, total_fp, total_fn)
    macro_f1 = sum(metric["f1"] for metric in per_field_metrics.values()) / len(HEADER_FIELDS)
    line_item_metrics = score_line_items(
        ground_truths, predictions, num_tol=tolerance, normalized=True
    )

    total_samples = len(records)
    validity_pct = (100.0 * strict_valid_count / total_samples) if total_samples else 0.0
    return {
        "task": "thai_doc",
        "num_samples": total_samples,
        "mode": mode,
        "strict_json_validity_pct": validity_pct,
        "header_micro_f1_pct": 100.0 * micro_metrics["f1"],
        "header_macro_f1_pct": 100.0 * macro_f1,
        "line_item_f1_pct": 100.0 * line_item_metrics["f1"],
        "header_metrics": {
            "micro": micro_metrics,
            "macro_f1": macro_f1,
            "per_field": per_field_metrics,
        },
        "line_item_metrics": line_item_metrics,
    }, error_cases


def evaluate_code_grade(
    records: list[dict[str, Any]],
    schema: dict[str, Any],
    mode: str = "cot_json",
    score_tolerance: float = 0.01,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    total_samples = len(records)
    strict_valid_count = 0
    consistent_count = 0
    expected_scores: list[float] = []
    predicted_scores: list[float] = []
    expected_verdicts: list[str] = []
    predicted_verdicts: list[str] = []
    error_cases: list[dict[str, Any]] = []

    for record in records:
        ground_truth = record["ground_truth"]
        raw_output = record.get("raw_output", "")
        parsed, parse_errors = parse_and_validate(
            raw_output, schema, mode=mode, require_think=(mode == "cot_json")
        )
        if not parse_errors and parsed is not None:
            strict_valid_count += 1
            _, gate_errors, _ = check_code_grade(
                raw_output,
                schema,
                score_tolerance=score_tolerance,
                require_think_block=(mode == "cot_json"),
            )
            if not gate_errors:
                consistent_count += 1
            expected_scores.append(float(ground_truth["total_score"]))
            predicted_scores.append(float(parsed["total_score"]))
            expected_verdicts.append(ground_truth["verdict"])
            predicted_verdicts.append(parsed["verdict"])
        else:
            error_cases.append(
                {
                    "doc_id": record.get("doc_id") or record.get("submission_id"),
                    "errors": parse_errors,
                    "raw_output": raw_output,
                }
            )

    if expected_scores:
        score_diffs = [
            pred - exp for exp, pred in zip(expected_scores, predicted_scores, strict=True)
        ]
        mae = sum(abs(diff) for diff in score_diffs) / len(score_diffs)
        rmse = math.sqrt(sum(diff * diff for diff in score_diffs) / len(score_diffs))
        matches = sum(
            exp == pred for exp, pred in zip(expected_verdicts, predicted_verdicts, strict=True)
        )
        verdict_accuracy_pct = 100.0 * matches / len(expected_verdicts)
        verdict_macro_f1_pct = 100.0 * float(
            f1_score(expected_verdicts, predicted_verdicts, average="macro", zero_division=0)
        )
        qwk: float | None = None
        has_variance = len(set(expected_scores)) > 1 or len(set(predicted_scores)) > 1
        if len(expected_scores) >= 2 and has_variance:
            rounded_expected = [round(score) for score in expected_scores]
            rounded_predicted = [round(score) for score in predicted_scores]
            kappa = float(
                cohen_kappa_score(rounded_expected, rounded_predicted, weights="quadratic")
            )
            qwk = None if math.isnan(kappa) else round(kappa, 4)
    else:
        mae = 0.0
        rmse = 0.0
        verdict_accuracy_pct = 0.0
        verdict_macro_f1_pct = 0.0
        qwk = None

    validity_pct = round(100.0 * strict_valid_count / total_samples, 2) if total_samples else 0.0
    consistency_pct = round(100.0 * consistent_count / total_samples, 2) if total_samples else 0.0
    return {
        "task": "code_grade",
        "num_samples": total_samples,
        "scored_samples": len(expected_scores),
        "mode": mode,
        "strict_json_validity_pct": validity_pct,
        "rubric_consistency_pct": consistency_pct,
        "score_mae": round(mae, 4),
        "score_rmse": round(rmse, 4),
        "qwk": qwk,
        "verdict_accuracy_pct": round(verdict_accuracy_pct, 2),
        "verdict_macro_f1_pct": round(verdict_macro_f1_pct, 2),
    }, error_cases
