"""Template-based group-stratified Train/Val/Test split generator with leakage audit."""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image

from common import load_jsonl, save_jsonl

try:
    import imagehash as _imagehash
except ImportError:
    _imagehash = None

SPLIT_NAMES = ("train", "val", "test")


def compute_dhash(image_path: Path) -> str | None:
    """Compute perceptual hash (imagehash pHash if installed, else 8x8 PIL dHash)."""
    if not image_path.exists():
        return None
    with Image.open(image_path) as img:
        if _imagehash is not None:
            return str(_imagehash.phash(img))
        px = list(img.convert("L").resize((9, 8), Image.Resampling.BILINEAR).getdata())
        bits = 0
        for r in range(8):
            for c in range(8):
                bits = (bits << 1) | int(px[r * 9 + c] > px[r * 9 + c + 1])
        return f"{bits:016x}"


def split_by_template(
    records: list[dict[str, Any]],
    ratios: tuple[float, float, float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> dict[str, list[dict[str, Any]]]:
    """Assign each template_id to exactly one split via marginal squared-error minimization."""
    if not records:
        raise ValueError("Manifest is empty.")
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        groups[str(rec["template_id"])].append(rec)
    if len(groups) < 3:
        raise ValueError("Need at least 3 distinct template_id values.")

    ratio_map = dict(zip(SPLIT_NAMES, ratios, strict=True))
    targets = {n: ratio_map[n] * len(records) for n in SPLIT_NAMES}
    total_types = Counter(r["doc_type"] for r in records)

    items = list(groups.items())
    random.Random(seed).shuffle(items)
    items.sort(key=lambda kv: len(kv[1]), reverse=True)

    assigned: dict[str, list[dict[str, Any]]] = {n: [] for n in SPLIT_NAMES}
    type_counts: dict[str, Counter[str]] = {n: Counter() for n in SPLIT_NAMES}

    def _delta_sq(old: float, new: float, target: float) -> float:
        d = max(target, 1.0)
        return ((new - target) / d) ** 2 - ((old - target) / d) ** 2

    for idx, (_, recs) in enumerate(items):
        if idx < 3:
            chosen = SPLIT_NAMES[idx]
        else:
            rec_types = Counter(r["doc_type"] for r in recs)
            chosen = min(
                SPLIT_NAMES,
                key=lambda n: (
                    _delta_sq(len(assigned[n]), len(assigned[n]) + len(recs), targets[n])
                    + sum(
                        _delta_sq(
                            type_counts[n][dt],
                            type_counts[n][dt] + cnt,
                            total_types[dt] * ratio_map[n],
                        )
                        for dt, cnt in rec_types.items()
                    )
                ),
            )
        assigned[chosen].extend(recs)
        type_counts[chosen].update(r["doc_type"] for r in recs)
    return assigned


def _pair_overlaps(sets: dict[str, set[str]]) -> dict[str, list[str]]:
    return {
        "train_val": sorted(sets["train"] & sets["val"]),
        "train_test": sorted(sets["train"] & sets["test"]),
        "val_test": sorted(sets["val"] & sets["test"]),
    }


def audit_splits(
    splits: dict[str, list[dict[str, Any]]],
    base_dir: Path | None = None,
    max_class_drift: float = 0.05,
    check_hashes: bool = True,
) -> dict[str, Any]:
    templates = {n: {str(r["template_id"]) for r in splits[n]} for n in SPLIT_NAMES}
    tpl_overlaps = _pair_overlaps(templates)

    hash_counts = {"train_val": 0, "train_test": 0, "val_test": 0}
    hashes_checked = 0
    if check_hashes:
        split_hashes: dict[str, set[str]] = {n: set() for n in SPLIT_NAMES}
        for n in SPLIT_NAMES:
            for r in splits[n]:
                p = Path(r["image_path"])
                h = compute_dhash(p if p.is_absolute() or base_dir is None else base_dir / p)
                if h is not None:
                    hashes_checked += 1
                    split_hashes[n].add(h)
        hash_counts = {k: len(v) for k, v in _pair_overlaps(split_hashes).items()}

    all_recs = [r for n in SPLIT_NAMES for r in splits[n]]
    all_types = sorted({r["doc_type"] for r in all_recs})
    global_dist = {
        dt: sum(r["doc_type"] == dt for r in all_recs) / len(all_recs) for dt in all_types
    }
    split_dist = {
        n: {
            dt: (sum(r["doc_type"] == dt for r in splits[n]) / len(splits[n]) if splits[n] else 0.0)
            for dt in all_types
        }
        for n in SPLIT_NAMES
    }
    max_drift = max(
        abs(split_dist[n][dt] - global_dist[dt]) for n in SPLIT_NAMES for dt in all_types
    )

    complexity = {}
    for n in SPLIT_NAMES:
        recs = splits[n]
        counts = [r["line_item_count"] for r in recs if r.get("line_item_count") is not None]
        complexity[n] = {
            "pages": len(recs),
            "templates": len(templates[n]),
            "noisy_ratio": round(sum(bool(r.get("is_noisy")) for r in recs) / len(recs), 4)
            if recs
            else 0.0,
            "avg_line_items": round(sum(counts) / len(counts), 2) if counts else None,
        }

    return {
        "zero_template_overlap": all(not v for v in tpl_overlaps.values()),
        "template_overlaps": tpl_overlaps,
        "zero_hash_overlap": all(v == 0 for v in hash_counts.values()),
        "hashes_checked": hashes_checked,
        "hash_overlaps": hash_counts,
        "global_doc_type_dist": {k: round(v, 4) for k, v in global_dist.items()},
        "split_doc_type_dist": {
            n: {k: round(v, 4) for k, v in d.items()} for n, d in split_dist.items()
        },
        "max_class_drift": round(max_drift, 4),
        "class_balance_pass": max_drift <= max_class_drift,
        "complexity": complexity,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Create template-based train/val/test splits.")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("data/splits"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ratios", type=float, nargs=3, default=(0.70, 0.15, 0.15))
    p.add_argument("--max-class-drift", type=float, default=0.05)
    p.add_argument("--no-hash-check", action="store_true")
    args = p.parse_args()

    splits = split_by_template(load_jsonl(args.manifest), ratios=tuple(args.ratios), seed=args.seed)
    audit = audit_splits(
        splits,
        base_dir=Path.cwd(),
        max_class_drift=args.max_class_drift,
        check_hashes=not args.no_hash_check,
    )
    for n, recs in splits.items():
        save_jsonl(recs, args.out_dir / f"{n}.jsonl")
    (args.out_dir / "split_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if not audit["zero_template_overlap"]:
        raise SystemExit("ERROR: Template leakage detected across splits!")
    if not audit["zero_hash_overlap"]:
        raise SystemExit("ERROR: Duplicate image hash detected across splits!")
    print(f"Splits written to {args.out_dir} | max_class_drift={audit['max_class_drift']:.4f}")


if __name__ == "__main__":
    main()
