"""Rejection sampling filter for 30B teacher distillation outputs."""

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import Counter
from pathlib import Path
from typing import Any

from eval.metrics import parse_and_validate


def is_valid_thai_tax_id(tax_id: str) -> bool:
    """Validate Thai 13-digit Tax ID / National ID using official Mod-11 check digit."""
    if len(tax_id) != 13 or not tax_id.isdigit():
        return False
    total = sum(int(tax_id[i]) * (13 - i) for i in range(12))
    check = (11 - (total % 11)) % 10
    return check == int(tax_id[12])


def check_distilled_record(
    raw_output: str,
    schema: dict[str, Any],
    *,
    arithmetic_tolerance: float = 0.05,
    min_year: int = 2015,
    max_year: int | None = None,
    check_tax_id_checksum: bool = True,
    require_think_block: bool = True,
) -> tuple[dict[str, Any] | None, list[str], list[str]]:
    """Return (parsed_json, rejection_reasons, warnings) for one teacher generation."""
    if max_year is None:
        max_year = dt.date.today().year

    warnings: list[str] = []
    parsed, reasons = parse_and_validate(
        raw_output,
        schema,
        mode="cot_json" if require_think_block else "direct_json",
        require_think=require_think_block,
    )
    if parsed is None or any(
        r.startswith(("schema_error", "invalid_json", "markdown_fence", "missing_json", "json_root"))
        for r in reasons
    ):
        return parsed, reasons, warnings

    # Domain Format Gate: Tax IDs
    for key in ("seller_tax_id", "buyer_tax_id"):
        tax_id = parsed.get(key)
        if tax_id is not None and check_tax_id_checksum and not is_valid_thai_tax_id(tax_id):
            reasons.append(f"invalid_tax_id_checksum:{key}")

    # Domain Format Gate: Issue Date bounds (catches forgotten พ.ศ. -> ค.ศ. -543 conversion)
    issue_date = parsed.get("issue_date")
    if issue_date is not None:
        try:
            d = dt.date.fromisoformat(issue_date)
            if not (min_year <= d.year <= max_year):
                reasons.append(f"issue_date_out_of_range:{d.year}")
        except ValueError:
            reasons.append("issue_date_invalid_calendar")

    # Arithmetic Consistency Gate
    subtotal = parsed.get("subtotal")
    vat = parsed.get("vat_amount")
    grand_total = parsed.get("grand_total")
    if subtotal is not None and vat is not None and grand_total is not None:
        if abs((subtotal + vat) - grand_total) > arithmetic_tolerance:
            reasons.append("arithmetic_subtotal_plus_vat_mismatch")

    line_items = parsed.get("line_items") or []
    item_amounts = [item["amount"] for item in line_items if item.get("amount") is not None]
    if item_amounts and (subtotal is not None or grand_total is not None):
        items_sum = sum(item_amounts)
        matches_sub = subtotal is not None and abs(items_sum - subtotal) <= arithmetic_tolerance
        matches_grand = grand_total is not None and abs(items_sum - grand_total) <= arithmetic_tolerance
        if not (matches_sub or matches_grand):
            reasons.append("arithmetic_line_items_sum_mismatch")

    for idx, item in enumerate(line_items):
        q, up, amt = item.get("quantity"), item.get("unit_price"), item.get("amount")
        if q is not None and up is not None and amt is not None:
            if abs((q * up) - amt) > arithmetic_tolerance:
                warnings.append(f"line_item_qty_price_mismatch:{idx}")

    return parsed, reasons, warnings


def filter_file(
    input_path: Path,
    schema_path: Path,
    out_path: Path,
    stats_path: Path,
    *,
    arithmetic_tolerance: float = 0.05,
    min_year: int = 2015,
    check_tax_id_checksum: bool = True,
    require_think_block: bool = True,
) -> dict[str, Any]:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    rejection_counts: Counter[str] = Counter()
    warning_counts: Counter[str] = Counter()
    total = 0
    accepted: list[dict[str, Any]] = []

    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            total += 1
            rec = json.loads(line)
            parsed, reasons, warnings = check_distilled_record(
                rec.get("raw_output", ""),
                schema,
                arithmetic_tolerance=arithmetic_tolerance,
                min_year=min_year,
                check_tax_id_checksum=check_tax_id_checksum,
                require_think_block=require_think_block,
            )
            for w in warnings:
                warning_counts[w.split(":")[0]] += 1
            if reasons:
                for r in reasons:
                    rejection_counts[r.split(":")[0]] += 1
                continue
            accepted.append({**rec, "parsed_json": parsed, "warnings": warnings})

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in accepted:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "total": total,
        "accepted": len(accepted),
        "rejected": total - len(accepted),
        "pass_rate_pct": round((100.0 * len(accepted) / total), 2) if total else 0.0,
        "rejection_counts": dict(rejection_counts),
        "warning_counts": dict(warning_counts),
    }
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter distilled teacher outputs.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--schema", type=Path, default=Path("configs/schema.json"))
    parser.add_argument("--out", type=Path, default=Path("data/distilled/teacher_filtered.jsonl"))
    parser.add_argument("--stats", type=Path, default=Path("data/distilled/rejection_stats.json"))
    parser.add_argument("--tolerance", type=float, default=0.05)
    parser.add_argument("--min-year", type=int, default=2015)
    parser.add_argument("--no-tax-checksum", action="store_true")
    parser.add_argument("--no-require-think", action="store_true")
    args = parser.parse_args()

    stats = filter_file(
        args.input,
        args.schema,
        args.out,
        args.stats,
        arithmetic_tolerance=args.tolerance,
        min_year=args.min_year,
        check_tax_id_checksum=not args.no_tax_checksum,
        require_think_block=not args.no_require_think,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
