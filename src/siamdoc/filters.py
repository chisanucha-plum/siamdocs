"""Unified parsing, schema validation, and rejection sampling (thai_doc & code_grade).

Thai 13-digit Tax ID / National ID Mod-11 check digit:
  check = (11 - sum(int(d[i]) * (13 - i) for i in range(12)) % 11) % 10
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

from jsonschema import Draft202012Validator

from siamdoc.io import FATAL_PARSE_PREFIXES, JSON_TAG_RE, THINK_RE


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


def is_valid_thai_tax_id(tax_id: str) -> bool:
    if len(tax_id) != 13 or not tax_id.isdigit():
        return False
    return (11 - sum(int(tax_id[i]) * (13 - i) for i in range(12)) % 11) % 10 == int(tax_id[12])


def expected_verdict(
    total: float, max_total: float, pass_ratio: float = 0.80, partial_ratio: float = 0.40
) -> str:
    ratio = total / max_total if max_total > 0 else 0.0
    return "pass" if ratio >= pass_ratio else ("partial" if ratio >= partial_ratio else "fail")


def check_thai_doc(
    raw_output: str,
    schema: dict[str, Any],
    *,
    arithmetic_tolerance: float = 0.05,
    min_year: int = 2015,
    max_year: int | None = None,
    check_tax_id_checksum: bool = True,
    require_think_block: bool = True,
) -> tuple[dict[str, Any] | None, list[str], list[str]]:
    max_year = dt.date.today().year if max_year is None else max_year
    warnings: list[str] = []
    mode = "cot_json" if require_think_block else "direct_json"
    parsed, reasons = parse_and_validate(
        raw_output, schema, mode=mode, require_think=require_think_block
    )
    if parsed is None or any(r.startswith(FATAL_PARSE_PREFIXES) for r in reasons):
        return parsed, reasons, warnings

    if check_tax_id_checksum:
        for key in ("seller_tax_id", "buyer_tax_id"):
            if parsed.get(key) is not None and not is_valid_thai_tax_id(parsed[key]):
                reasons.append(f"invalid_tax_id_checksum:{key}")

    if parsed.get("issue_date") is not None:
        try:
            year = dt.date.fromisoformat(parsed["issue_date"]).year
            if not (min_year <= year <= max_year):
                reasons.append(f"issue_date_out_of_range:{year}")
        except ValueError:
            reasons.append("issue_date_invalid_calendar")

    sub, vat, grand = parsed.get("subtotal"), parsed.get("vat_amount"), parsed.get("grand_total")
    if None not in (sub, vat, grand) and abs((sub + vat) - grand) > arithmetic_tolerance:
        reasons.append("arithmetic_subtotal_plus_vat_mismatch")

    items = parsed.get("line_items") or []
    amounts = [i["amount"] for i in items if i.get("amount") is not None]
    if amounts and (sub is not None or grand is not None):
        total = sum(amounts)
        ok_sub = sub is not None and abs(total - sub) <= arithmetic_tolerance
        ok_grand = grand is not None and abs(total - grand) <= arithmetic_tolerance
        if not (ok_sub or ok_grand):
            reasons.append("arithmetic_line_items_sum_mismatch")

    for idx, i in enumerate(items):
        q, up, amt = i.get("quantity"), i.get("unit_price"), i.get("amount")
        if None not in (q, up, amt) and abs((q * up) - amt) > arithmetic_tolerance:
            warnings.append(f"line_item_qty_price_mismatch:{idx}")

    return parsed, reasons, warnings


def check_code_grade(
    raw_output: str,
    schema: dict[str, Any],
    *,
    score_tolerance: float = 0.01,
    pass_ratio: float = 0.80,
    partial_ratio: float = 0.40,
    require_think_block: bool = True,
) -> tuple[dict[str, Any] | None, list[str], list[str]]:
    mode = "cot_json" if require_think_block else "direct_json"
    parsed, reasons = parse_and_validate(
        raw_output, schema, mode=mode, require_think=require_think_block
    )
    if parsed is None or any(r.startswith(FATAL_PARSE_PREFIXES) for r in reasons):
        return parsed, reasons, []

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

    return parsed, reasons, []
