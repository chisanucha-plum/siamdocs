"""Field-level F1, Strict JSON Validity, and Hungarian line-item matching.

Refs:
  - SciPy `scipy.optimize.linear_sum_assignment`: https://docs.scipy.org/
  - JSON Schema Draft 2020-12: `jsonschema.Draft202012Validator`
"""

from __future__ import annotations

import json
from decimal import Decimal
from difflib import SequenceMatcher
from typing import Any

from jsonschema import Draft202012Validator
from scipy.optimize import linear_sum_assignment

from common import JSON_TAG_RE, THINK_RE
from eval.normalizer import normalize_document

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


def extract_output_blocks(
    raw_text: str, mode: str = "direct_json"
) -> tuple[str | None, str | None]:
    think = THINK_RE.search(raw_text)
    json_tag = JSON_TAG_RE.search(raw_text)
    json_text = (
        json_tag[1].strip() if json_tag else (raw_text.strip() if mode == "direct_json" else None)
    )
    return (think[1].strip() if think else None), json_text


def parse_and_validate(
    raw_text: str,
    schema: dict[str, Any],
    mode: str = "direct_json",
    require_think: bool = False,
) -> tuple[dict[str, Any] | None, list[str]]:
    errors: list[str] = []
    think_text, json_text = extract_output_blocks(raw_text, mode=mode)
    if require_think and not think_text:
        errors.append("missing_think_block")
    if json_text is None:
        return None, [*errors, "missing_json_block"]
    if "```" in json_text:
        return None, [*errors, "markdown_fence_inside_json"]
    try:
        parsed = json.loads(json_text)
    except json.JSONDecodeError as exc:
        return None, [*errors, f"invalid_json: {exc.msg}"]
    if not isinstance(parsed, dict):
        return None, [*errors, "json_root_not_object"]
    errors.extend(
        f"schema_error: {e.message}" for e in Draft202012Validator(schema).iter_errors(parsed)
    )
    return parsed, errors


def values_match(
    gt_val: Any, pred_val: Any, field: str, num_tol: Decimal = Decimal("0.01")
) -> bool:
    if gt_val is None or pred_val is None:
        return gt_val is None and pred_val is None
    if field in NUMERIC_FIELDS and isinstance(gt_val, Decimal) and isinstance(pred_val, Decimal):
        return abs(gt_val - pred_val) <= num_tol
    return gt_val == pred_val


def _update_counts(counts: list[int], gv: Any, pv: Any, field: str, num_tol: Decimal) -> None:
    g_empty = gv is None or gv == ""
    p_empty = pv is None or pv == ""
    if g_empty and p_empty:
        return
    if not g_empty and not p_empty and values_match(gv, pv, field, num_tol):
        counts[0] += 1  # TP
    else:
        if not p_empty:
            counts[1] += 1  # FP
        if not g_empty:
            counts[2] += 1  # FN


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "precision": p,
        "recall": r,
        "f1": (2 * p * r / (p + r)) if (p + r) else 0.0,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _non_empty_fields(item: dict[str, Any]) -> int:
    return sum(1 for f in LINE_ITEM_FIELDS if item.get(f) not in (None, ""))


def score_header_fields(
    gts: list[dict[str, Any]],
    preds: list[dict[str, Any] | None],
    num_tol: Decimal = Decimal("0.01"),
    *,
    normalized: bool = False,
) -> dict[str, Any]:
    per_field_counts = {f: [0, 0, 0] for f in HEADER_FIELDS}
    for gt_raw, pred_raw in zip(gts, preds, strict=True):
        gt = gt_raw if normalized else normalize_document(gt_raw)
        pred = (
            None if pred_raw is None else (pred_raw if normalized else normalize_document(pred_raw))
        )
        for f in HEADER_FIELDS:
            _update_counts(
                per_field_counts[f], gt.get(f), pred.get(f) if pred else None, f, num_tol
            )

    per_field = {f: _prf(*c) for f, c in per_field_counts.items()}
    totals = [sum(c[i] for c in per_field_counts.values()) for i in range(3)]
    return {
        "micro": _prf(*totals),
        "macro_f1": sum(m["f1"] for m in per_field.values()) / len(HEADER_FIELDS),
        "per_field": per_field,
    }


def _item_sim(gt_item: dict[str, Any], pred_item: dict[str, Any], num_tol: Decimal) -> float:
    desc = SequenceMatcher(
        None, gt_item.get("description", ""), pred_item.get("description", "")
    ).ratio()
    amt = (
        1.0
        if values_match(gt_item.get("amount"), pred_item.get("amount"), "amount", num_tol)
        else 0.0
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


def evaluate_predictions(
    records: list[dict[str, Any]],
    schema: dict[str, Any],
    mode: str = "direct_json",
    num_tol: float = 0.01,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    tol = Decimal(str(num_tol))
    gts: list[dict[str, Any]] = []
    preds: list[dict[str, Any] | None] = []
    error_cases: list[dict[str, Any]] = []
    strict_valid = 0

    for rec in records:
        raw = rec.get("raw_output", "")
        parsed, errors = parse_and_validate(
            raw, schema, mode=mode, require_think=(mode == "cot_json")
        )
        gts.append(normalize_document(rec["ground_truth"]))
        if not errors and parsed is not None:
            strict_valid += 1
            preds.append(normalize_document(parsed))
        else:
            usable = parsed is not None and not any(e.startswith("invalid_json") for e in errors)
            preds.append(normalize_document(parsed) if usable else None)
            error_cases.append({"doc_id": rec.get("doc_id"), "errors": errors, "raw_output": raw})

    n = len(records)
    header = score_header_fields(gts, preds, num_tol=tol, normalized=True)
    line_items = score_line_items(gts, preds, num_tol=tol, normalized=True)
    return {
        "num_samples": n,
        "mode": mode,
        "strict_json_validity_pct": (100.0 * strict_valid / n) if n else 0.0,
        "header_micro_f1_pct": 100.0 * header["micro"]["f1"],
        "header_macro_f1_pct": 100.0 * header["macro_f1"],
        "line_item_f1_pct": 100.0 * line_items["f1"],
        "header_metrics": header,
        "line_item_metrics": line_items,
    }, error_cases
