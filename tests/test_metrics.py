import json
from pathlib import Path

from eval.metrics import evaluate_predictions, parse_and_validate, score_line_items

SCHEMA = json.loads(Path("configs/schema.json").read_text(encoding="utf-8"))


def _sample_gt():
    return {
        "doc_type": "receipt",
        "doc_number": "RC-001",
        "issue_date": "2026-03-15",
        "seller_name": "บริษัท สยามด็อก จำกัด",
        "seller_tax_id": "0105556001235",
        "buyer_name": None,
        "buyer_tax_id": None,
        "currency": "THB",
        "subtotal": 300.0,
        "vat_amount": 21.0,
        "grand_total": 321.0,
        "line_items": [
            {"description": "กาแฟเย็น", "quantity": 2, "unit_price": 50.0, "amount": 100.0},
            {"description": "แซนด์วิช", "quantity": 1, "unit_price": 200.0, "amount": 200.0},
        ],
    }


def test_parse_rejects_markdown_fences():
    raw = "```json\n" + json.dumps(_sample_gt()) + "\n```"
    parsed, errors = parse_and_validate(raw, SCHEMA, mode="direct_json")
    assert parsed is None
    assert "markdown_fence_inside_json" in errors


def test_line_item_hungarian_matching_handles_reordered_rows():
    gt = _sample_gt()
    pred = _sample_gt()
    pred["line_items"] = list(reversed(pred["line_items"]))
    score = score_line_items([gt], [pred])
    assert score["f1"] == 1.0


def test_evaluate_predictions_perfect_with_thai_format_normalization():
    gt = _sample_gt()
    pred_valid_schema = dict(gt)
    pred_valid_schema["seller_name"] = "บจก. สยามด็อก"
    pred_valid_schema["grand_total"] = 321.005  # within +/-0.01 tolerance

    records = [
        {
            "doc_id": "doc_1",
            "ground_truth": gt,
            "raw_output": f"<think>ok</think><json>{json.dumps(pred_valid_schema)}</json>",
        }
    ]
    summary, errors = evaluate_predictions(records, SCHEMA, mode="cot_json")
    assert errors == []
    assert summary["strict_json_validity_pct"] == 100.0
    assert summary["header_micro_f1_pct"] == 100.0
    assert summary["line_item_f1_pct"] == 100.0
