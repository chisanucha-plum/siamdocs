"""Unified rejection-sampling CLI for thai_doc and code_grade."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from siamdoc.filters import check_code_grade, check_thai_doc
from siamdoc.io import load_jsonl, save_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Filter distilled teacher outputs.")
    parser.add_argument("--task", choices=("thai_doc", "code_grade"), default="thai_doc")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--schema", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stats", type=Path, required=True)
    parser.add_argument("--no-require-think", action="store_true")
    args = parser.parse_args()

    if args.schema is not None:
        schema_path = args.schema
    elif args.task == "thai_doc":
        schema_path = Path("configs/schema_doc.json")
    else:
        schema_path = Path("configs/schema_code_grade.json")

    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    checker = check_thai_doc if args.task == "thai_doc" else check_code_grade

    records = load_jsonl(args.input)
    rejection_counts: Counter[str] = Counter()
    warning_counts: Counter[str] = Counter()
    accepted_records = []

    for record in records:
        parsed_json, reasons, warnings = checker(
            record.get("raw_output", ""),
            schema,
            require_think_block=not args.no_require_think,
        )
        warning_counts.update(warning.split(":")[0] for warning in warnings)
        if reasons:
            rejection_counts.update(reason.split(":")[0] for reason in reasons)
        else:
            accepted_records.append(
                {**record, "task": args.task, "parsed_json": parsed_json, "warnings": warnings}
            )

    save_jsonl(accepted_records, args.out)
    total_count = len(records)
    pass_rate_pct = round(100.0 * len(accepted_records) / total_count, 2) if total_count else 0.0
    stats = {
        "task": args.task,
        "total": total_count,
        "accepted": len(accepted_records),
        "rejected": total_count - len(accepted_records),
        "pass_rate_pct": pass_rate_pct,
        "rejection_counts": dict(rejection_counts),
        "warning_counts": dict(warning_counts),
    }

    args.stats.parent.mkdir(parents=True, exist_ok=True)
    args.stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
