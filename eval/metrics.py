"""Field-level F1, Strict JSON Validity, and Hungarian line-item matching metrics."""

from __future__ import annotations

import json
import re
from decimal import Decimal
from difflib import SequenceMatcher
from typing import Any

from jsonschema import Draft202012Validator
from scipy.optimize import linear_sum_assignment

from eval.normalizer import normalize_document

HEADER_FIELDS: tuple[str, ...] = (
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
LINE_ITEM_FIELDS: tuple[str, ...] = ("description", "quantity", "unit_price", "amount")
NUMERIC_FIELDS: frozenset[str] = frozenset(
    {"subtotal", "vat_amount", "grand_total", "quantity", "unit_price", "amount"}
)

_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)
_JSON_TAG_RE = re.compile(r"<json>(.*?)</json>", re.DOTALL)


def extract_output_blocks(raw_text: str, mode: str = "direct_json") -> tuple[str | None, str | None]:
    """Extract (think_text, json_text) from model output without stripping invalid markdown fences."""
    think_match = _THINK_RE.search(raw_text)
    think_text = think_match.group(1).strip() if think_match else None

    json_match = _JSON_TAG_RE.search(raw_text)
    if json_match:
        return think_text, json_match.group(1).strip()

    if mode == "direct_json":
        return think_text, raw_text.strip()

    return think_text, None


def parse_and_validate(
    raw_text: str,
    schema: dict[str, Any],
    mode: str = "direct_json",
    require_think: bool = False,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Parse model output and validate strictly against JSON Schema."""
    errors: list[str] = []
    think_text, json_text = extract_output_blocks(raw_text, mode=mode)

    if require_think and not think_text:
        errors.append("missing_think_block")
    if json_text is None:
        errors.append("missing_json_block")
        return None, errors
    if "```" in json_text:
        errors.append("markdown_fence_inside_json")
        return None, errors

    try:
        parsed = json.loads(json_text)
    except json.JSONDecodeError as exc:
        errors.append(f"invalid_json: {exc.msg}")
        return None, errors

    if not isinstance(parsed, dict):
        errors.append("json_root_not_object")
        return None, errors

    validator = Draft202012Validator(schema)
    schema_errors = [e.message for e in validator.iter_errors(parsed)]
    if schema_errors:
        errors.extend(f"schema_error: {m}" for m in schema_errors)
        return parsed, errors

    return parsed, errors


def values_match(gt_val: Any, pred_val: Any, field: str, num_tol: Decimal = Decimal("0.01")) -> bool:
    """Compare normalized values with numeric tolerance for monetary/quantity fields."""
    if gt_val is None or pred_val is None:
        return gt_val is None and pred_val is None
    if field in NUMERIC_FIELDS and isinstance(gt_val, Decimal) and isinstance(pred_val, Decimal):
        return abs(gt_val - pred_val) <= num_tol
    return gt_val == pred_val


def _prf(tp: int, fp: int, fn: int) -> dict[str, float]:
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def score_header_fields(
    gts: list[dict[str, Any]],
    preds: list[dict[str, Any] | None],
    num_tol: Decimal = Decimal("0.01"),
) -> dict[str, Any]:
    """Compute micro/macro and per-field P/R/F1 across normalized header fields."""
    per_field_counts = {f: [0, 0, 0] for f in HEADER_FIELDS}  # tp, fp, fn
    total_tp = total_fp = total_fn = 0

    for gt_raw, pred_raw in zip(gts, preds):
        gt = normalize_document(gt_raw)
        pred = normalize_document(pred_raw) if pred_raw is not None else None

        for field in HEADER_FIELDS:
            gv = gt.get(field)
            pv = pred.get(field) if pred is not None else None
            if gv is None and pv is None:
                continue
            if values_match(gv, pv, field, num_tol=num_tol):
                per_field_counts[field][0] += 1
                total_tp += 1
            elif gv is None and pv is not None:
                per_field_counts[field][1] += 1
                total_fp += 1
            elif gv is not None and pv is None:
                per_field_counts[field][2] += 1
                total_fn += 1
            else:
                per_field_counts[field][1] += 1
                per_field_counts[field][2] += 1
                total_fp += 1
                total_fn += 1

    per_field = {f: _prf(*counts) for f, counts in per_field_counts.items()}
    macro_f1 = sum(m["f1"] for m in per_field.values()) / len(HEADER_FIELDS)
    micro = _prf(total_tp, total_fp, total_fn)
    return {"micro": micro, "macro_f1": macro_f1, "per_field": per_field}


def _line_item_similarity(gt_item: dict[str, Any], pred_item: dict[str, Any], num_tol: Decimal) -> float:
    desc_sim = SequenceMatcher(None, gt_item.get("description", ""), pred_item.get("description", "")).ratio()
    amt_match = 1.0 if values_match(gt_item.get("amount"), pred_item.get("amount"), "amount", num_tol) else 0.0
    return 0.6 * desc_sim + 0.4 * amt_match


def score_line_items(
    gts: list[dict[str, Any]],
    preds: list[dict[str, Any] | None],
    num_tol: Decimal = Decimal("0.01"),
) -> dict[str, float]:
    """Compute field-level F1 over line items using Hungarian bipartite matching."""
    tp = fp = fn = 0
    for gt_raw, pred_raw in zip(gts, preds):
        gt_items = normalize_document(gt_raw)["line_items"]
        pred_items = normalize_document(pred_raw)["line_items"] if pred_raw is not None else []

        if not gt_items and not pred_items:
            continue

        if not gt_items:
            for p_item in pred_items:
                fp += sum(1 for f in LINE_ITEM_FIELDS if p_item.get(f) not in (None, ""))
            continue
        if not pred_items:
            for g_item in gt_items:
                fn += sum(1 for f in LINE_ITEM_FIELDS if g_item.get(f) not in (None, ""))
            continue

        cost = [
            [1.0 - _line_item_similarity(g, p, num_tol) for p in pred_items]
            for g in gt_items
        ]
        row_ind, col_ind = linear_sum_assignment(cost)
        matched_gt = set(row_ind.tolist())
        matched_pred = set(col_ind.tolist())

        for r, c in zip(row_ind, col_ind):
            g_item = gt_items[r]
            p_item = pred_items[c]
            for field in LINE_ITEM_FIELDS:
                gv = g_item.get(field)
                pv = p_item.get(field)
                gv_empty = gv is None or gv == ""
                pv_empty = pv is None or pv == ""
                if gv_empty and pv_empty:
                    continue
                if values_match(gv, pv, field, num_tol=num_tol):
                    tp += 1
                elif gv_empty:
                    fp += 1
                elif pv_empty:
                    fn += 1
                else:
                    fp += 1
                    fn += 1

        for idx, g_item in enumerate(gt_items):
            if idx not in matched_gt:
                fn += sum(1 for f in LINE_ITEM_FIELDS if g_item.get(f) not in (None, ""))
        for idx, p_item in enumerate(pred_items):
            if idx not in matched_pred:
                fp += sum(1 for f in LINE_ITEM_FIELDS if p_item.get(f) not in (None, ""))

    return _prf(tp, fp, fn)


def evaluate_predictions(
    records: list[dict[str, Any]],
    schema: dict[str, Any],
    mode: str = "direct_json",
    num_tol: float = 0.01,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Evaluate a list of {doc_id, ground_truth, raw_output} records."""
    tol = Decimal(str(num_tol))
    gts: list[dict[str, Any]] = []
    valid_preds: list[dict[str, Any] | None] = []
    strict_valid = 0
    error_cases: list[dict[str, Any]] = []

    for rec in records:
        gt = rec["ground_truth"]
        raw = rec.get("raw_output", "")
        parsed, errors = parse_and_validate(
            raw, schema, mode=mode, require_think=(mode == "cot_json")
        )
        gts.append(gt)
        if not errors and parsed is not None:
            strict_valid += 1
            valid_preds.append(parsed)
        else:
            valid_preds.append(parsed if parsed is not None and not any(e.startswith("invalid_json") for e in errors) else None)
            error_cases.append(
                {
                    "doc_id": rec.get("doc_id"),
                    "errors": errors,
                    "raw_output": raw,
                }
            )

    n = len(records)
    header = score_header_fields(gts, valid_preds, num_tol=tol)
    line_items = score_line_items(gts, valid_preds, num_tol=tol)

    summary = {
        "num_samples": n,
        "mode": mode,
        "strict_json_validity_pct": (100.0 * strict_valid / n) if n else 0.0,
        "header_micro_f1_pct": 100.0 * header["micro"]["f1"],
        "header_macro_f1_pct": 100.0 * header["macro_f1"],
        "line_item_f1_pct": 100.0 * line_items["f1"],
        "header_metrics": header,
        "line_item_metrics": line_items,
    }
    return summary, error_cases
