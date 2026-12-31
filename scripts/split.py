"""Group-stratified split by template_id (thai_doc) or assignment_id (code_grade)."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

from siamdoc.io import load_jsonl, save_jsonl

try:
    import imagehash
except ImportError:
    imagehash = None

SPLIT_NAMES = ("train", "val", "test")


def compute_image_hash(image_path: Path) -> str | None:
    if not image_path.exists():
        return None
    with Image.open(image_path) as image:
        if imagehash is not None:
            return str(imagehash.phash(image))

        resized = image.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        pixels = list(resized.getdata())
        hash_bits = 0
        for row in range(8):
            row_offset = row * 9
            for col in range(8):
                is_brighter = int(pixels[row_offset + col] > pixels[row_offset + col + 1])
                hash_bits = (hash_bits << 1) | is_brighter
        return f"{hash_bits:016x}"


def _squared_error_delta(old_count: float, new_count: float, target_count: float) -> float:
    scale = max(target_count, 1.0)
    old_error = (old_count - target_count) / scale
    new_error = (new_count - target_count) / scale
    return (new_error**2) - (old_error**2)


def split_by_group(
    records: list[dict[str, Any]],
    *,
    group_key: str = "template_id",
    stratify_key: str = "doc_type",
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    if not records:
        raise ValueError("Manifest is empty.")

    grouped_records: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped_records[str(record[group_key])].append(record)

    if len(grouped_records) < 3:
        raise ValueError(f"Need at least 3 distinct {group_key} values.")

    ratio_by_split = dict(zip(SPLIT_NAMES, ratios, strict=True))
    target_sizes = {name: ratio_by_split[name] * len(records) for name in SPLIT_NAMES}
    total_strata = Counter(record.get(stratify_key, "default") for record in records)

    # Shuffle first for deterministic tie-breaking, then assign largest groups first.
    group_items = list(grouped_records.items())
    random.Random(seed).shuffle(group_items)
    group_items.sort(key=lambda item: len(item[1]), reverse=True)

    splits: dict[str, list[dict[str, Any]]] = {name: [] for name in SPLIT_NAMES}
    strata_by_split: dict[str, Counter[str]] = {name: Counter() for name in SPLIT_NAMES}

    for group_index, (_, group_records) in enumerate(group_items):
        if group_index < 3:
            chosen_split = SPLIT_NAMES[group_index]
        else:
            group_strata = Counter(record.get(stratify_key, "default") for record in group_records)

            def assignment_cost(
                split_name: str, strata: Counter[str] = group_strata, size: int = len(group_records)
            ) -> float:
                current_size = len(splits[split_name])
                cost = _squared_error_delta(
                    current_size, current_size + size, target_sizes[split_name]
                )
                for stratum, count in strata.items():
                    current_count = strata_by_split[split_name][stratum]
                    target_count = total_strata[stratum] * ratio_by_split[split_name]
                    cost += _squared_error_delta(current_count, current_count + count, target_count)
                return cost

            chosen_split = min(SPLIT_NAMES, key=assignment_cost)

        splits[chosen_split].extend(group_records)
        strata_by_split[chosen_split].update(
            record.get(stratify_key, "default") for record in group_records
        )

    return splits


def _pairwise_overlaps(sets_by_split: dict[str, set[str]]) -> dict[str, list[str]]:
    return {
        "train_val": sorted(sets_by_split["train"] & sets_by_split["val"]),
        "train_test": sorted(sets_by_split["train"] & sets_by_split["test"]),
        "val_test": sorted(sets_by_split["val"] & sets_by_split["test"]),
    }


def audit_splits(
    splits: dict[str, list[dict[str, Any]]],
    *,
    group_key: str = "template_id",
    stratify_key: str = "doc_type",
    base_dir: Path | None = None,
    max_class_drift: float = 0.05,
    check_hashes: bool = True,
) -> dict[str, Any]:
    groups_by_split = {
        name: {str(record[group_key]) for record in splits[name]} for name in SPLIT_NAMES
    }
    group_overlaps = _pairwise_overlaps(groups_by_split)

    hash_overlap_counts = {"train_val": 0, "train_test": 0, "val_test": 0}
    hashes_checked = 0
    if check_hashes:
        hashes_by_split: dict[str, set[str]] = {name: set() for name in SPLIT_NAMES}
        for split_name in SPLIT_NAMES:
            for record in splits[split_name]:
                if not record.get("image_path"):
                    continue
                raw_path = Path(record["image_path"])
                resolved_path = (
                    raw_path if raw_path.is_absolute() or base_dir is None else base_dir / raw_path
                )
                image_hash = compute_image_hash(resolved_path)
                if image_hash is not None:
                    hashes_checked += 1
                    hashes_by_split[split_name].add(image_hash)
        hash_overlap_counts = {
            pair: len(overlap) for pair, overlap in _pairwise_overlaps(hashes_by_split).items()
        }

    all_records = [record for name in SPLIT_NAMES for record in splits[name]]
    labels = sorted({record.get(stratify_key, "default") for record in all_records})
    global_dist = {
        label: sum(record.get(stratify_key, "default") == label for record in all_records)
        / len(all_records)
        for label in labels
    }

    max_drift = 0.0
    for split_name in SPLIT_NAMES:
        split_records = splits[split_name]
        for label in labels:
            if split_records:
                label_count = sum(
                    record.get(stratify_key, "default") == label for record in split_records
                )
                split_ratio = label_count / len(split_records)
            else:
                split_ratio = 0.0
            max_drift = max(max_drift, abs(split_ratio - global_dist[label]))

    return {
        "group_key": group_key,
        "zero_group_overlap": all(not overlap for overlap in group_overlaps.values()),
        "group_overlaps": group_overlaps,
        "zero_hash_overlap": all(count == 0 for count in hash_overlap_counts.values()),
        "hashes_checked": hashes_checked,
        "hash_overlaps": hash_overlap_counts,
        "max_class_drift": round(max_drift, 4),
        "class_balance_pass": max_drift <= max_class_drift,
        "sizes": {
            name: {"rows": len(splits[name]), "groups": len(groups_by_split[name])}
            for name in SPLIT_NAMES
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create leakage-free group-stratified splits.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--group-key", default="template_id")
    parser.add_argument("--stratify-key", default="doc_type")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ratios", type=float, nargs=3, default=(0.70, 0.15, 0.15))
    parser.add_argument("--max-class-drift", type=float, default=0.05)
    parser.add_argument("--no-hash-check", action="store_true")
    args = parser.parse_args()

    records = load_jsonl(args.manifest)
    splits = split_by_group(
        records,
        group_key=args.group_key,
        stratify_key=args.stratify_key,
        ratios=tuple(args.ratios),
        seed=args.seed,
    )
    audit = audit_splits(
        splits,
        group_key=args.group_key,
        stratify_key=args.stratify_key,
        base_dir=Path.cwd(),
        max_class_drift=args.max_class_drift,
        check_hashes=not args.no_hash_check,
    )

    for split_name, split_records in splits.items():
        save_jsonl(split_records, args.out_dir / f"{split_name}.jsonl")
    audit_path = args.out_dir / "split_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    if not audit["zero_group_overlap"] or not audit["zero_hash_overlap"]:
        raise SystemExit(f"ERROR: Leakage detected! {audit}")
    print(f"Splits saved to {args.out_dir} | max_class_drift={audit['max_class_drift']:.4f}")


if __name__ == "__main__":
    main()
