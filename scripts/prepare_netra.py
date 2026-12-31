"""Download a real subset of botnick/Netra-Thai-Accounting-Synth into SiamDoc format.

Source (CC BY-SA 4.0): https://huggingface.co/datasets/botnick/Netra-Thai-Accounting-Synth
Maps Netra `tax_invoice` / `abbr_tax_invoice` -> `tax_invoice` and `receipt` -> `receipt`.
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from siamdoc.filters import check_thai_doc
from siamdoc.io import save_jsonl

DATASET_ID = "botnick/Netra-Thai-Accounting-Synth"
DOC_TYPE_MAP = {
    "tax_invoice": "tax_invoice",
    "abbr_tax_invoice": "tax_invoice",
    "receipt": "receipt",
}
ALLOWED_CURRENCIES = {"THB", "USD", "EUR", "OTHER"}
NON_DIGIT_RE = re.compile(r"\D+")


def _fetch_rows(config: str, split: str, offset: int, length: int = 100) -> list[dict[str, Any]]:
    url = (
        f"https://datasets-server.huggingface.co/rows"
        f"?dataset={DATASET_ID}&config={config}&split={split}&offset={offset}&length={length}"
    )
    with urllib.request.urlopen(url, timeout=30) as response:
        payload = json.loads(response.read().decode("utf-8"))
    return [entry["row"] for entry in payload.get("rows", [])]


def _clean_tax_id(raw_value: Any) -> str | None:
    if not raw_value:
        return None
    digits = NON_DIGIT_RE.sub("", str(raw_value))
    return digits if len(digits) == 13 else None


def _to_number(raw_value: Any) -> float | None:
    if raw_value is None or isinstance(raw_value, bool):
        return None
    try:
        return round(float(raw_value), 2)
    except (TypeError, ValueError):
        return None


def convert_netra_kie(row: dict[str, Any]) -> dict[str, Any] | None:
    mapped_doc_type = DOC_TYPE_MAP.get(row.get("doc_type", ""))
    if mapped_doc_type is None:
        return None

    kie = json.loads(row["kie"])
    seller = kie.get("seller") or {}
    buyer = kie.get("buyer") or {}
    currency = str(kie.get("currency") or "THB").upper()
    if currency not in ALLOWED_CURRENCIES:
        currency = "OTHER"

    line_items = []
    for item in kie.get("items") or []:
        description = str(item.get("desc") or "").strip()
        if not description:
            continue
        line_items.append(
            {
                "description": description,
                "quantity": _to_number(item.get("qty")),
                "unit_price": _to_number(item.get("unit_price")),
                "amount": _to_number(item.get("amount")),
            }
        )

    return {
        "doc_type": mapped_doc_type,
        "doc_number": kie.get("doc_no"),
        "issue_date": kie.get("date"),
        "seller_name": seller.get("name"),
        "seller_tax_id": _clean_tax_id(seller.get("tax_id")),
        "buyer_name": buyer.get("name"),
        "buyer_tax_id": _clean_tax_id(buyer.get("tax_id")),
        "currency": currency,
        "subtotal": _to_number(kie.get("subtotal")),
        "vat_amount": _to_number(kie.get("vat")),
        "grand_total": _to_number(kie.get("total")),
        "line_items": line_items,
    }


def _download_split(
    config_targets: list[tuple[str, int]],
    split: str,
    schema: dict[str, Any],
    archive: zipfile.ZipFile,
    colab_image_dir: str,
    max_year: int,
) -> tuple[list[dict[str, Any]], int, int]:
    accepted: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    skipped_filter = 0
    checksum_failures = 0

    for config_name, target_count in config_targets:
        collected = 0
        offset = 0
        while collected < target_count:
            rows = _fetch_rows(config_name, split, offset=offset, length=100)
            if not rows:
                break
            offset += len(rows)

            for row in rows:
                if collected >= target_count:
                    break
                row_id = str(row["id"])
                if row_id in seen_ids:
                    continue
                converted = convert_netra_kie(row)
                if converted is None:
                    continue

                raw_json = json.dumps(converted, ensure_ascii=False)
                # Synthetic tax IDs in Netra may not satisfy Mod-11; check separately for stats.
                _, reasons_strict, _ = check_thai_doc(
                    raw_json,
                    schema,
                    max_year=max_year,
                    check_tax_id_checksum=True,
                    require_think_block=False,
                )
                _, reasons, _ = check_thai_doc(
                    raw_json,
                    schema,
                    max_year=max_year,
                    check_tax_id_checksum=False,
                    require_think_block=False,
                )
                if reasons:
                    skipped_filter += 1
                    continue
                if any(reason.startswith("invalid_tax_id_checksum") for reason in reasons_strict):
                    checksum_failures += 1

                image_info = row.get("image") or {}
                image_url = image_info.get("src")
                if not image_url:
                    continue
                extension = ".png" if ".png" in image_url.lower() else ".jpg"
                file_name = f"{split}_{config_name}_{collected:04d}{extension}"
                with urllib.request.urlopen(image_url, timeout=30) as img_response:
                    archive.writestr(file_name, img_response.read())

                seen_ids.add(row_id)
                accepted.append(
                    {
                        "doc_id": f"{split}_{row_id}",
                        "task": "thai_doc",
                        "source": DATASET_ID,
                        "source_config": config_name,
                        "image_path": f"{colab_image_dir}/{file_name}",
                        "parsed_json": converted,
                        "ground_truth": converted,
                        "raw_output": raw_json,
                    }
                )
                collected += 1

    return accepted, skipped_filter, checksum_failures


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Netra subset for SiamDoc Colab training.")
    parser.add_argument("--train-per-config", type=int, default=250)
    parser.add_argument("--val-per-config", type=int, default=30)
    parser.add_argument("--out-dir", type=Path, default=Path("data/distilled"))
    parser.add_argument("--schema", type=Path, default=Path("configs/schema_doc.json"))
    parser.add_argument("--colab-image-dir", default="/content/siamdoc_images")
    parser.add_argument("--max-year", type=int, default=2027)
    args = parser.parse_args()

    schema = json.loads(args.schema.read_text(encoding="utf-8"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = args.out_dir / "netra_images.zip"

    config_targets_train = [("accounting", args.train_per_config), ("forms", args.train_per_config)]
    config_targets_val = [("accounting", args.val_per_config), ("forms", args.val_per_config)]

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_STORED) as archive:
        train_rows, train_skipped, train_bad_checksum = _download_split(
            config_targets_train, "train", schema, archive, args.colab_image_dir, args.max_year
        )
        val_rows, val_skipped, val_bad_checksum = _download_split(
            config_targets_val, "validation", schema, archive, args.colab_image_dir, args.max_year
        )

    save_jsonl(train_rows, args.out_dir / "doc_filtered.jsonl")
    save_jsonl(val_rows, args.out_dir / "val.jsonl")
    summary = {
        "source": DATASET_ID,
        "train_count": len(train_rows),
        "val_count": len(val_rows),
        "train_skipped_filter": train_skipped,
        "val_skipped_filter": val_skipped,
        "train_tax_id_non_mod11": train_bad_checksum,
        "val_tax_id_non_mod11": val_bad_checksum,
        "zip_size_mb": round(zip_path.stat().st_size / (1024**2), 2),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
