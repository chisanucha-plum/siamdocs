"""Unified evaluation metrics for thai_doc (F1/Hungarian) and code_grade (MAE/RMSE/QWK).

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


def _values_match(gv: Any, pv: Any, field: str, tol: Decimal) -> bool:
    if gv is None or pv is None:
        return gv is None and pv is None
    if field in NUMERIC_FIELDS and isinstance(gv, Decimal) and isinstance(pv, Decimal):
        return abs(gv - pv) <= tol
    return gv == pv


def _update_counts(counts: list[int], gv: Any, pv: Any, field: str, tol: Decimal) -> None:
    g_empty, p_empty = gv is None or gv == "", pv is None or pv == ""
    if g_empty and p_empty:
        return
    if not g_empty and not p_empty and _values_match(gv, pv, field, tol):
        counts[0] += 1
    else:
        counts[1] += int(not p_empty)
        counts[2] += int(not g_empty)


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
    return {"precision": p, "recall": r, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def _non_empty_fields(item: dict[str, Any]) -> int:
    return sum(1 for f in LINE_ITEM_FIELDS if item.get(f) not in (None, ""))


def _item_sim(gt_item: dict[str, Any], pred_item: dict[str, Any], tol: Decimal) -> float:
    desc = SequenceMatcher(
        None, gt_item.get("description", ""), pred_item.get("description", "")
    ).ratio()
    amt = (
        1.0 if _values_match(gt_item.get("amount"), pred_item.get("amount"), "amount", tol) else 0.0
    )
    return 0.6 * desc + 0.4 * amt


def score_line_items(
    gts: list[dict[str, Any]],
    preds: list[dict[str, Any] | None],
    num_tol: Decimal = Decimal("0.01"),
    *,
    normalized: bool = False,
) -> dict[str, float]:
    counts = [0, 0, 0]
    for gt_raw, pred_raw in zip(gts, preds, strict=True):
        gt_items = (gt_raw if normalized else normalize_document(gt_raw))["line_items"]
        pred_items = (
            []
            if pred_raw is None
            else (pred_raw if normalized else normalize_document(pred_raw))["line_items"]
        )
        if not gt_items or not pred_items:
            counts[1] += sum(_non_empty_fields(p) for p in pred_items)
            counts[2] += sum(_non_empty_fields(g) for g in gt_items)
            continue
        cost = [[1.0 - _item_sim(g, p, num_tol) for p in pred_items] for g in gt_items]
        row_ind, col_ind = linear_sum_assignment(cost)
        for r, c in zip(row_ind, col_ind, strict=True):
            for f in LINE_ITEM_FIELDS:
                _update_counts(counts, gt_items[r].get(f), pred_items[c].get(f), f, num_tol)
        counts[2] += sum(
            _non_empty_fields(g) for i, g in enumerate(gt_items) if i not in set(row_ind.tolist())
        )
        counts[1] += sum(
            _non_empty_fields(p) for i, p in enumerate(pred_items) if i not in set(col_ind.tolist())
        )
    return _prf(*counts)


def evaluate_thai_doc(
    records: list[dict[str, Any]],
    schema: dict[str, Any],
    mode: str = "direct_json",
    num_tol: float = 0.01,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    tol = Decimal(str(num_tol))
    gts, preds, errors_out = [], [], []
    strict_valid = 0
    for rec in records:
        raw = rec.get("raw_output", "")
        parsed, errs = parse_and_validate(
            raw, schema, mode=mode, require_think=(mode == "cot_json")
        )
        gts.append(normalize_document(rec["ground_truth"]))
        if not errs and parsed is not None:
            strict_valid += 1
            preds.append(normalize_document(parsed))
        else:
            usable = parsed is not None and not any(e.startswith("invalid_json") for e in errs)
            preds.append(normalize_document(parsed) if usable else None)
            errors_out.append({"doc_id": rec.get("doc_id"), "errors": errs, "raw_output": raw})

    per_field_counts = {f: [0, 0, 0] for f in HEADER_FIELDS}
    for gt, pred in zip(gts, preds, strict=True):
        for f in HEADER_FIELDS:
            _update_counts(per_field_counts[f], gt.get(f), pred.get(f) if pred else None, f, tol)
    per_field = {f: _prf(*c) for f, c in per_field_counts.items()}
    micro = _prf(*(sum(c[i] for c in per_field_counts.values()) for i in range(3)))
    macro_f1 = sum(m["f1"] for m in per_field.values()) / len(HEADER_FIELDS)
    line_items = score_line_items(gts, preds, num_tol=tol, normalized=True)
    n = len(records)
    return {
        "task": "thai_doc",
        "num_samples": n,
        "mode": mode,
        "strict_json_validity_pct": (100.0 * strict_valid / n) if n else 0.0,
        "header_micro_f1_pct": 100.0 * micro["f1"],
        "header_macro_f1_pct": 100.0 * macro_f1,
        "line_item_f1_pct": 100.0 * line_items["f1"],
        "header_metrics": {"micro": micro, "macro_f1": macro_f1, "per_field": per_field},
        "line_item_metrics": line_items,
    }, errors_out


def evaluate_code_grade(
    records: list[dict[str, Any]],
    schema: dict[str, Any],
    mode: str = "cot_json",
    score_tolerance: float = 0.01,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    n = len(records)
    strict_valid = arithmetic_ok = 0
    gt_scores, pred_scores, gt_v, pred_v, errors_out = [], [], [], [], []
    for rec in records:
        gt, raw = rec["ground_truth"], rec.get("raw_output", "")
        parsed, errs = parse_and_validate(
            raw, schema, mode=mode, require_think=(mode == "cot_json")
        )
        if not errs and parsed is not None:
            strict_valid += 1
            _, gate_errs, _ = check_code_grade(
                raw,
                schema,
                score_tolerance=score_tolerance,
                require_think_block=(mode == "cot_json"),
            )
            arithmetic_ok += int(not gate_errs)
            gt_scores.append(float(gt["total_score"]))
            pred_scores.append(float(parsed["total_score"]))
            gt_v.append(gt["verdict"])
            pred_v.append(parsed["verdict"])
        else:
            errors_out.append(
                {
                    "doc_id": rec.get("doc_id") or rec.get("submission_id"),
                    "errors": errs,
                    "raw_output": raw,
                }
            )

    if gt_scores:
        diffs = [p - g for g, p in zip(gt_scores, pred_scores, strict=True)]
        mae = sum(abs(d) for d in diffs) / len(diffs)
        rmse = math.sqrt(sum(d * d for d in diffs) / len(diffs))
        acc = 100.0 * sum(g == p for g, p in zip(gt_v, pred_v, strict=True)) / len(gt_v)
        macro_f1 = 100.0 * float(f1_score(gt_v, pred_v, average="macro", zero_division=0))
        qwk: float | None = None
        if len(gt_scores) >= 2 and (len(set(gt_scores)) > 1 or len(set(pred_scores)) > 1):
            val = float(
                cohen_kappa_score(
                    [round(x) for x in gt_scores],
                    [round(x) for x in pred_scores],
                    weights="quadratic",
                )
            )
            qwk = None if math.isnan(val) else round(val, 4)
    else:
        mae = rmse = acc = macro_f1 = 0.0
        qwk = None

    return {
        "task": "code_grade",
        "num_samples": n,
        "scored_samples": len(gt_scores),
        "mode": mode,
        "strict_json_validity_pct": round(100.0 * strict_valid / n, 2) if n else 0.0,
        "rubric_consistency_pct": round(100.0 * arithmetic_ok / n, 2) if n else 0.0,
        "score_mae": round(mae, 4),
        "score_rmse": round(rmse, 4),
        "qwk": qwk,
        "verdict_accuracy_pct": round(acc, 2),
        "verdict_macro_f1_pct": round(macro_f1, 2),
    }, errors_out
