"""Unified rejection-sampling CLI for thai_doc and code_grade."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from siamdoc.filters import check_code_grade, check_thai_doc
from siamdoc.io import load_jsonl, save_jsonl


def main() -> None:
    p = argparse.ArgumentParser(description="Filter distilled teacher outputs.")
    p.add_argument("--task", choices=("thai_doc", "code_grade"), default="thai_doc")
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--schema", type=Path, default=None)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stats", type=Path, required=True)
    p.add_argument("--no-require-think", action="store_true")
    a = p.parse_args()

    default_schema = (
        "configs/schema_doc.json" if a.task == "thai_doc" else "configs/schema_code_grade.json"
    )
    schema = json.loads((a.schema or Path(default_schema)).read_text(encoding="utf-8"))
    checker = check_thai_doc if a.task == "thai_doc" else check_code_grade

    records = load_jsonl(a.input)
    rejections: Counter[str] = Counter()
    warnings_c: Counter[str] = Counter()
    accepted = []

    for rec in records:
        parsed, reasons, warns = checker(
            rec.get("raw_output", ""), schema, require_think_block=not a.no_require_think
        )
        warnings_c.update(w.split(":")[0] for w in warns)
        if reasons:
            rejections.update(r.split(":")[0] for r in reasons)
        else:
            accepted.append({**rec, "task": a.task, "parsed_json": parsed, "warnings": warns})

    save_jsonl(accepted, a.out)
    total = len(records)
    stats = {
        "task": a.task,
        "total": total,
        "accepted": len(accepted),
        "rejected": total - len(accepted),
        "pass_rate_pct": round(100.0 * len(accepted) / total, 2) if total else 0.0,
        "rejection_counts": dict(rejections),
        "warning_counts": dict(warnings_c),
    }
    a.stats.parent.mkdir(parents=True, exist_ok=True)
    a.stats.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
