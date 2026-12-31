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
    import imagehash as _imagehash
except ImportError:
    _imagehash = None

SPLIT_NAMES = ("train", "val", "test")


def compute_dhash(image_path: Path) -> str | None:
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
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        groups[str(rec[group_key])].append(rec)
    if len(groups) < 3:
        raise ValueError(f"Need at least 3 distinct {group_key} values.")

    ratio_map = dict(zip(SPLIT_NAMES, ratios, strict=True))
    targets = {n: ratio_map[n] * len(records) for n in SPLIT_NAMES}
    total_strata = Counter(rec.get(stratify_key, "default") for rec in records)

    items = list(groups.items())
    random.Random(seed).shuffle(items)
    items.sort(key=lambda kv: len(kv[1]), reverse=True)

    assigned: dict[str, list[dict[str, Any]]] = {n: [] for n in SPLIT_NAMES}
    strata_counts: dict[str, Counter[str]] = {n: Counter() for n in SPLIT_NAMES}

    def _delta_sq(old: float, new: float, target: float) -> float:
        d = max(target, 1.0)
        return ((new - target) / d) ** 2 - ((old - target) / d) ** 2

    for idx, (_, recs) in enumerate(items):
        if idx < 3:
            chosen = SPLIT_NAMES[idx]
        else:
            rec_strata = Counter(r.get(stratify_key, "default") for r in recs)
            chosen = min(
                SPLIT_NAMES,
                key=lambda n: (
                    _delta_sq(len(assigned[n]), len(assigned[n]) + len(recs), targets[n])
                    + sum(
                        _delta_sq(
                            strata_counts[n][s],
                            strata_counts[n][s] + c,
                            total_strata[s] * ratio_map[n],
                        )
                        for s, c in rec_strata.items()
                    )
                ),
            )
        assigned[chosen].extend(recs)
        strata_counts[chosen].update(r.get(stratify_key, "default") for r in recs)
    return assigned


def _pair_overlaps(sets: dict[str, set[str]]) -> dict[str, list[str]]:
    return {
        "train_val": sorted(sets["train"] & sets["val"]),
        "train_test": sorted(sets["train"] & sets["test"]),
        "val_test": sorted(sets["val"] & sets["test"]),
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
    groups = {n: {str(r[group_key]) for r in splits[n]} for n in SPLIT_NAMES}
    group_overlaps = _pair_overlaps(groups)

    hash_counts = {"train_val": 0, "train_test": 0, "val_test": 0}
    hashes_checked = 0
    if check_hashes:
        split_hashes: dict[str, set[str]] = {n: set() for n in SPLIT_NAMES}
        for n in SPLIT_NAMES:
            for r in splits[n]:
                if not r.get("image_path"):
                    continue
                p = Path(r["image_path"])
                h = compute_dhash(p if p.is_absolute() or base_dir is None else base_dir / p)
                if h is not None:
                    hashes_checked += 1
                    split_hashes[n].add(h)
        hash_counts = {k: len(v) for k, v in _pair_overlaps(split_hashes).items()}

    all_recs = [r for n in SPLIT_NAMES for r in splits[n]]
    labels = sorted({r.get(stratify_key, "default") for r in all_recs})
    global_dist = {
        s: sum(r.get(stratify_key, "default") == s for r in all_recs) / len(all_recs)
        for s in labels
    }
    split_dist = {
        n: {
            s: (
                sum(r.get(stratify_key, "default") == s for r in splits[n]) / len(splits[n])
                if splits[n]
                else 0.0
            )
            for s in labels
        }
        for n in SPLIT_NAMES
    }
    max_drift = max(abs(split_dist[n][s] - global_dist[s]) for n in SPLIT_NAMES for s in labels)

    return {
        "group_key": group_key,
        "zero_group_overlap": all(not v for v in group_overlaps.values()),
        "group_overlaps": group_overlaps,
        "zero_hash_overlap": all(v == 0 for v in hash_counts.values()),
        "hashes_checked": hashes_checked,
        "hash_overlaps": hash_counts,
        "max_class_drift": round(max_drift, 4),
        "class_balance_pass": max_drift <= max_class_drift,
        "sizes": {n: {"rows": len(splits[n]), "groups": len(groups[n])} for n in SPLIT_NAMES},
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Create leakage-free group-stratified splits.")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("data/splits"))
    p.add_argument("--group-key", default="template_id")
    p.add_argument("--stratify-key", default="doc_type")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--ratios", type=float, nargs=3, default=(0.70, 0.15, 0.15))
    p.add_argument("--max-class-drift", type=float, default=0.05)
    p.add_argument("--no-hash-check", action="store_true")
    a = p.parse_args()

    splits = split_by_group(
        load_jsonl(a.manifest),
        group_key=a.group_key,
        stratify_key=a.stratify_key,
        ratios=tuple(a.ratios),
        seed=a.seed,
    )
    audit = audit_splits(
        splits,
        group_key=a.group_key,
        stratify_key=a.stratify_key,
        base_dir=Path.cwd(),
        max_class_drift=a.max_class_drift,
        check_hashes=not a.no_hash_check,
    )
    for n, recs in splits.items():
        save_jsonl(recs, a.out_dir / f"{n}.jsonl")
    (a.out_dir / "split_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if not audit["zero_group_overlap"] or not audit["zero_hash_overlap"]:
        raise SystemExit(f"ERROR: Leakage detected! {audit}")
    print(f"Splits -> {a.out_dir} | max_class_drift={audit['max_class_drift']:.4f}")


if __name__ == "__main__":
    main()
