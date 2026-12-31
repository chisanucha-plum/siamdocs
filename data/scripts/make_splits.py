"""Template-based group-stratified Train/Val/Test split generator with leakage audit."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

try:
    import imagehash as _imagehash
except ImportError:
    _imagehash = None


def compute_dhash(image_path: Path) -> str | None:
    """Compute perceptual hash (via imagehash if installed, else PIL 8x8 dHash)."""
    if not image_path.exists():
        return None
    with Image.open(image_path) as img:
        if _imagehash is not None:
            return str(_imagehash.phash(img))
        gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
        pixels = list(gray.getdata())
        bits = 0
        for row in range(8):
            row_start = row * 9
            for col in range(8):
                bits = (bits << 1) | (1 if pixels[row_start + col] > pixels[row_start + col + 1] else 0)
        return f"{bits:016x}"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(records: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def split_by_template(
    records: list[dict[str, Any]],
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Assign each template_id exclusively to train, val, or test while balancing doc_type ratios."""
    if not records:
        raise ValueError("Manifest is empty.")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        groups[str(rec["template_id"])].append(rec)

    if len(groups) < 3:
        raise ValueError("Need at least 3 distinct template_id values for train/val/test split.")

    rng = random.Random(seed)
    split_names = ("train", "val", "test")
    total_pages = len(records)
    total_doc_types = Counter(r["doc_type"] for r in records)
    targets = {name: ratio * total_pages for name, ratio in zip(split_names, ratios)}

    # Sort templates deterministically with random tie-break, largest first for tighter packing
    template_items = list(groups.items())
    rng.shuffle(template_items)
    template_items.sort(key=lambda kv: len(kv[1]), reverse=True)

    assigned: dict[str, list[dict[str, Any]]] = {name: [] for name in split_names}
    split_doc_counts: dict[str, Counter[str]] = {name: Counter() for name in split_names}
    split_templates: dict[str, set[str]] = {name: set() for name in split_names}

    # Ensure every split receives at least 1 template first
    for idx, (tpl_id, recs) in enumerate(template_items):
        if idx < 3:
            chosen = split_names[idx]
        else:
            def _marginal_cost(name: str) -> float:
                ratio_n = dict(zip(split_names, ratios))[name]
                old_size = len(assigned[name])
                new_size = old_size + len(recs)
                denom_s = max(targets[name], 1.0)
                size_delta = ((new_size - targets[name]) / denom_s) ** 2 - (
                    (old_size - targets[name]) / denom_s
                ) ** 2

                doc_delta = 0.0
                for dt_name, total_cnt in total_doc_types.items():
                    added_dt = sum(1 for r in recs if r["doc_type"] == dt_name)
                    if added_dt == 0:
                        continue
                    target_dt = total_cnt * ratio_n
                    denom_d = max(target_dt, 1.0)
                    old_dt = split_doc_counts[name][dt_name]
                    new_dt = old_dt + added_dt
                    doc_delta += ((new_dt - target_dt) / denom_d) ** 2 - (
                        (old_dt - target_dt) / denom_d
                    ) ** 2
                return size_delta + 1.0 * doc_delta

            chosen = min(split_names, key=_marginal_cost)

        assigned[chosen].extend(recs)
        split_templates[chosen].add(tpl_id)
        for r in recs:
            split_doc_counts[chosen][r["doc_type"]] += 1

    return assigned


def audit_splits(
    splits: dict[str, list[dict[str, Any]]],
    base_dir: Path | None = None,
    max_class_drift: float = 0.05,
    check_hashes: bool = True,
) -> dict[str, Any]:
    """Run 4 automated leakage & balance checks on train/val/test splits."""
    names = ("train", "val", "test")
    templates = {n: {str(r["template_id"]) for r in splits[n]} for n in names}

    overlaps = {
        "train_val": sorted(templates["train"] & templates["val"]),
        "train_test": sorted(templates["train"] & templates["test"]),
        "val_test": sorted(templates["val"] & templates["test"]),
    }
    zero_template_overlap = all(len(v) == 0 for v in overlaps.values())

    # Image hash overlap check
    hash_overlaps: dict[str, int] = {"train_val": 0, "train_test": 0, "val_test": 0}
    hashes_checked = 0
    if check_hashes:
        split_hashes: dict[str, set[str]] = {n: set() for n in names}
        for n in names:
            for r in splits[n]:
                raw_path = Path(r["image_path"])
                img_path = raw_path if raw_path.is_absolute() or base_dir is None else base_dir / raw_path
                h = compute_dhash(img_path)
                if h is not None:
                    hashes_checked += 1
                    split_hashes[n].add(h)
        hash_overlaps = {
            "train_val": len(split_hashes["train"] & split_hashes["val"]),
            "train_test": len(split_hashes["train"] & split_hashes["test"]),
            "val_test": len(split_hashes["val"] & split_hashes["test"]),
        }
    zero_hash_overlap = all(v == 0 for v in hash_overlaps.values())

    # Class balance drift
    all_recs = [r for n in names for r in splits[n]]
    all_types = sorted({r["doc_type"] for r in all_recs})
    global_dist = {
        dt_name: sum(1 for r in all_recs if r["doc_type"] == dt_name) / len(all_recs)
        for dt_name in all_types
    }
    split_dist: dict[str, dict[str, float]] = {}
    max_drift_seen = 0.0
    for n in names:
        recs = splits[n]
        dist = {
            dt_name: (sum(1 for r in recs if r["doc_type"] == dt_name) / len(recs) if recs else 0.0)
            for dt_name in all_types
        }
        split_dist[n] = dist
        for dt_name in all_types:
            max_drift_seen = max(max_drift_seen, abs(dist[dt_name] - global_dist[dt_name]))

    # Complexity balance
    complexity = {}
    for n in names:
        recs = splits[n]
        noisy_ratio = (sum(1 for r in recs if r.get("is_noisy")) / len(recs)) if recs else 0.0
        item_counts = [r["line_item_count"] for r in recs if "line_item_count" in r and r["line_item_count"] is not None]
        avg_items = (sum(item_counts) / len(item_counts)) if item_counts else None
        complexity[n] = {
            "pages": len(recs),
            "templates": len(templates[n]),
            "noisy_ratio": round(noisy_ratio, 4),
            "avg_line_items": round(avg_items, 2) if avg_items is not None else None,
        }

    return {
        "zero_template_overlap": zero_template_overlap,
        "template_overlaps": overlaps,
        "zero_hash_overlap": zero_hash_overlap,
        "hashes_checked": hashes_checked,
        "hash_overlaps": hash_overlaps,
        "global_doc_type_dist": {k: round(v, 4) for k, v in global_dist.items()},
        "split_doc_type_dist": {
            n: {k: round(v, 4) for k, v in d.items()} for n, d in split_dist.items()
        },
        "max_class_drift": round(max_drift_seen, 4),
        "class_balance_pass": max_drift_seen <= max_class_drift,
        "complexity": complexity,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Create template-based train/val/test splits.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data/splits"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ratios", type=float, nargs=3, default=(0.70, 0.15, 0.15))
    parser.add_argument("--max-class-drift", type=float, default=0.05)
    parser.add_argument("--no-hash-check", action="store_true")
    args = parser.parse_args()

    records = load_jsonl(args.manifest)
    splits = split_by_template(records, ratios=tuple(args.ratios), seed=args.seed)
    audit = audit_splits(
        splits,
        base_dir=Path.cwd(),
        max_class_drift=args.max_class_drift,
        check_hashes=not args.no_hash_check,
    )

    for name, recs in splits.items():
        save_jsonl(recs, args.out_dir / f"{name}.jsonl")

    audit_path = args.out_dir / "split_audit.json"
    audit_path.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")

    if not audit["zero_template_overlap"]:
        raise SystemExit("ERROR: Template leakage detected across splits!")
    if not audit["zero_hash_overlap"]:
        raise SystemExit("ERROR: Duplicate image hash detected across splits!")
    print(f"Splits written to {args.out_dir} | max_class_drift={audit['max_class_drift']:.4f}")


if __name__ == "__main__":
    main()
