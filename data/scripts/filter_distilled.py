"""Rejection sampling filter for 30B teacher distillation outputs.

Thai 13-digit Tax ID / National ID Mod-11 check digit:
  check = (11 - sum(int(d[i]) * (13 - i) for i in range(12)) % 11) % 10
  Ref: Mod-11 Thai TIN/National ID algorithm (see PyThaiNLP / python-stdnum `th.tin`).
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from collections import Counter
from pathlib import Path
from typing import Any

from common import FATAL_PARSE_PREFIXES, load_jsonl, save_jsonl
from eval.metrics import parse_and_validate


def is_valid_thai_tax_id(tax_id: str) -> bool:
    if len(tax_id) != 13 or not tax_id.isdigit():
        return False
    return (11 - sum(int(tax_id[i]) * (13 - i) for i in range(12)) % 11) % 10 == int(tax_id[12])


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
    max_year = dt.date.today().year if max_year is None else max_year
    warnings: list[str] = []
    parsed, reasons = parse_and_validate(
        raw_output,
        schema,
        mode="cot_json" if require_think_block else "direct_json",
        require_think=require_think_block,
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
    records = load_jsonl(input_path)
    rejection_counts: Counter[str] = Counter()
    warning_counts: Counter[str] = Counter()
    accepted: list[dict[str, Any]] = []

    for rec in records:
        parsed, reasons, warnings = check_distilled_record(
            rec.get("raw_output", ""),
            schema,
            arithmetic_tolerance=arithmetic_tolerance,
            min_year=min_year,
            check_tax_id_checksum=check_tax_id_checksum,
            require_think_block=require_think_block,
        )
        warning_counts.update(w.split(":")[0] for w in warnings)
        if reasons:
            rejection_counts.update(r.split(":")[0] for r in reasons)
        else:
            accepted.append({**rec, "parsed_json": parsed, "warnings": warnings})

    save_jsonl(accepted, out_path)
    total = len(records)
    stats = {
        "total": total,
        "accepted": len(accepted),
        "rejected": total - len(accepted),
        "pass_rate_pct": round(100.0 * len(accepted) / total, 2) if total else 0.0,
        "rejection_counts": dict(rejection_counts),
        "warning_counts": dict(warning_counts),
    }
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    return stats


def main() -> None:
    p = argparse.ArgumentParser(description="Filter distilled teacher outputs.")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--schema", type=Path, default=Path("configs/schema.json"))
    p.add_argument("--out", type=Path, default=Path("data/distilled/teacher_filtered.jsonl"))
    p.add_argument("--stats", type=Path, default=Path("data/distilled/rejection_stats.json"))
    p.add_argument("--tolerance", type=float, default=0.05)
    p.add_argument("--min-year", type=int, default=2015)
    p.add_argument("--no-tax-checksum", action="store_true")
    p.add_argument("--no-require-think", action="store_true")
    a = p.parse_args()
    print(
        json.dumps(
            filter_file(
                a.input,
                a.schema,
                a.out,
                a.stats,
                arithmetic_tolerance=a.tolerance,
                min_year=a.min_year,
                check_tax_id_checksum=not a.no_tax_checksum,
                require_think_block=not a.no_require_think,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
