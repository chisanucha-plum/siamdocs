"""Schema validation and rejection sampling for thai_doc and code_grade outputs.

Thai 13-digit Tax ID / National ID Mod-11 check digit:
  check = (11 - sum(int(d[i]) * (13 - i) for i in range(12)) % 11) % 10
"""

from __future__ import annotations

import datetime as dt
import json
from typing import Any

from jsonschema import Draft202012Validator

from siamdoc.io import FATAL_PARSE_PREFIXES, JSON_TAG_RE, THINK_TAG_RE


def extract_output_blocks(
    raw_text: str, mode: str = "direct_json"
) -> tuple[str | None, str | None]:
    think_match = THINK_TAG_RE.search(raw_text)
    think_text = think_match[1].strip() if think_match else None

    json_match = JSON_TAG_RE.search(raw_text)
    if json_match:
        return think_text, json_match[1].strip()
    if mode == "direct_json":
        return think_text, raw_text.strip()
    return think_text, None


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

    validator = Draft202012Validator(schema)
    for schema_error in validator.iter_errors(parsed):
        errors.append(f"schema_error: {schema_error.message}")
    return parsed, errors


def is_valid_thai_tax_id(tax_id: str) -> bool:
    if len(tax_id) != 13 or not tax_id.isdigit():
        return False
    weighted_sum = sum(int(tax_id[index]) * (13 - index) for index in range(12))
    expected_digit = (11 - (weighted_sum % 11)) % 10
    return expected_digit == int(tax_id[12])


def expected_verdict(
    total_score: float,
    max_total_score: float,
    pass_ratio: float = 0.80,
    partial_ratio: float = 0.40,
) -> str:
    ratio = total_score / max_total_score if max_total_score > 0 else 0.0
    if ratio >= pass_ratio:
        return "pass"
    if ratio >= partial_ratio:
        return "partial"
    return "fail"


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
    if max_year is None:
        max_year = dt.date.today().year

    mode = "cot_json" if require_think_block else "direct_json"
    parsed, reasons = parse_and_validate(
        raw_output, schema, mode=mode, require_think=require_think_block
    )
    if parsed is None or any(reason.startswith(FATAL_PARSE_PREFIXES) for reason in reasons):
        return parsed, reasons, []

    warnings: list[str] = []
    if check_tax_id_checksum:
        for tax_field in ("seller_tax_id", "buyer_tax_id"):
            tax_id = parsed.get(tax_field)
            if tax_id is not None and not is_valid_thai_tax_id(tax_id):
                reasons.append(f"invalid_tax_id_checksum:{tax_field}")

    issue_date = parsed.get("issue_date")
    if issue_date is not None:
        try:
            year = dt.date.fromisoformat(issue_date).year
            if not (min_year <= year <= max_year):
                reasons.append(f"issue_date_out_of_range:{year}")
        except ValueError:
            reasons.append("issue_date_invalid_calendar")

    subtotal = parsed.get("subtotal")
    vat_amount = parsed.get("vat_amount")
    grand_total = parsed.get("grand_total")
    if (
        subtotal is not None
        and vat_amount is not None
        and grand_total is not None
        and abs((subtotal + vat_amount) - grand_total) > arithmetic_tolerance
    ):
        reasons.append("arithmetic_subtotal_plus_vat_mismatch")

    line_items = parsed.get("line_items") or []
    item_amounts = [item["amount"] for item in line_items if item.get("amount") is not None]
    if item_amounts and (subtotal is not None or grand_total is not None):
        items_sum = sum(item_amounts)
        matches_subtotal = (
            subtotal is not None and abs(items_sum - subtotal) <= arithmetic_tolerance
        )
        matches_grand_total = (
            grand_total is not None and abs(items_sum - grand_total) <= arithmetic_tolerance
        )
        if not (matches_subtotal or matches_grand_total):
            reasons.append("arithmetic_line_items_sum_mismatch")

    for index, item in enumerate(line_items):
        quantity = item.get("quantity")
        unit_price = item.get("unit_price")
        amount = item.get("amount")
        if (
            quantity is not None
            and unit_price is not None
            and amount is not None
            and abs((quantity * unit_price) - amount) > arithmetic_tolerance
        ):
            warnings.append(f"line_item_qty_price_mismatch:{index}")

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
    if parsed is None or any(reason.startswith(FATAL_PARSE_PREFIXES) for reason in reasons):
        return parsed, reasons, []

    criteria = parsed["criteria"]
    for index, criterion in enumerate(criteria):
        score = criterion["score"]
        max_score = criterion["max_score"]
        if score < 0 or score > max_score + score_tolerance:
            reasons.append(f"criterion_score_out_of_bounds:{index}")

    score_sum = sum(criterion["score"] for criterion in criteria)
    if abs(score_sum - parsed["total_score"]) > score_tolerance:
        reasons.append("total_score_sum_mismatch")

    max_score_sum = sum(criterion["max_score"] for criterion in criteria)
    if abs(max_score_sum - parsed["max_total_score"]) > score_tolerance:
        reasons.append("max_total_score_sum_mismatch")

    want_verdict = expected_verdict(
        parsed["total_score"], parsed["max_total_score"], pass_ratio, partial_ratio
    )
    if parsed["verdict"] != want_verdict:
        reasons.append(f"verdict_mismatch:{parsed['verdict']}!={want_verdict}")

    return parsed, reasons, []
