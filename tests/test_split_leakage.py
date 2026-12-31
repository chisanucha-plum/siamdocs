from data.scripts.make_splits import audit_splits, split_by_template


def _synthetic_manifest(num_templates: int = 30):
    doc_types = ("tax_invoice", "receipt", "delivery_note")
    records = []
    idx = 0
    for t in range(num_templates):
        dt_name = doc_types[t % 3]
        for p in range(20):
            idx += 1
            records.append(
                {
                    "doc_id": f"doc_{idx:04d}",
                    "image_path": f"data/raw/missing_{idx:04d}.png",
                    "doc_type": dt_name,
                    "template_id": f"tpl_{t:03d}",
                    "is_noisy": (p % 5 == 0),
                    "line_item_count": 3 + (p % 4),
                }
            )
    return records


def test_split_has_zero_template_leakage_and_balanced_classes():
    # 60 templates with 70/15/15 -> 42/9/9 (each divisible by 3 doc_types)
    records = _synthetic_manifest(num_templates=60)
    splits = split_by_template(records, ratios=(0.70, 0.15, 0.15), seed=42)
    audit = audit_splits(splits, check_hashes=False, max_class_drift=0.05)

    assert audit["zero_template_overlap"] is True
    assert audit["class_balance_pass"] is True
    assert sum(len(v) for v in splits.values()) == len(records)


def test_audit_detects_template_leakage():
    splits = {
        "train": [
            {"doc_id": "1", "image_path": "a.png", "doc_type": "receipt", "template_id": "tpl_0"}
        ],
        "val": [
            {"doc_id": "2", "image_path": "b.png", "doc_type": "receipt", "template_id": "tpl_0"}
        ],
        "test": [
            {"doc_id": "3", "image_path": "c.png", "doc_type": "receipt", "template_id": "tpl_1"}
        ],
    }
    audit = audit_splits(splits, check_hashes=False)
    assert audit["zero_template_overlap"] is False
    assert audit["template_overlaps"]["train_val"] == ["tpl_0"]
