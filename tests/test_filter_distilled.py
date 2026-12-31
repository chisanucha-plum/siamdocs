import json
from pathlib import Path

from data.scripts.filter_distilled import check_distilled_record, is_valid_thai_tax_id

SCHEMA = json.loads(Path("configs/schema.json").read_text(encoding="utf-8"))


def _make_valid_thai_id(prefix12: str) -> str:
    total = sum(int(prefix12[i]) * (13 - i) for i in range(12))
    check = (11 - (total % 11)) % 10
    return f"{prefix12}{check}"


def test_thai_tax_id_checksum():
    valid = _make_valid_thai_id("010555600123")
    wrong = f"010555600123{(int(valid[-1]) + 1) % 10}"
    assert is_valid_thai_tax_id(valid) is True
    assert is_valid_thai_tax_id(wrong) is False
    assert is_valid_thai_tax_id("123") is False


def test_filter_accepts_consistent_teacher_output():
    tax_id = _make_valid_thai_id("010555600123")
    payload = {
        "doc_type": "tax_invoice",
        "doc_number": "IV001",
        "issue_date": "2026-03-15",
        "seller_name": "บริษัท ทดสอบ จำกัด",
        "seller_tax_id": tax_id,
        "buyer_name": None,
        "buyer_tax_id": None,
        "currency": "THB",
        "subtotal": 1000.0,
        "vat_amount": 70.0,
        "grand_total": 1070.0,
        "line_items": [
            {"description": "รายการ 1", "quantity": 2, "unit_price": 500.0, "amount": 1000.0}
        ],
    }
    raw = f"<think>Verified totals and BE->CE.</think><json>{json.dumps(payload)}</json>"
    parsed, reasons, warnings = check_distilled_record(raw, SCHEMA, max_year=2026)
    assert parsed is not None
    assert reasons == []
    assert warnings == []


def test_filter_catches_arithmetic_buddhist_year_and_missing_think():
    tax_id = _make_valid_thai_id("010555600123")
    payload = {
        "doc_type": "tax_invoice",
        "doc_number": "IV001",
        "issue_date": "2569-03-15",  # Forgot -543!
        "seller_name": "บริษัท ทดสอบ จำกัด",
        "seller_tax_id": tax_id,
        "buyer_name": None,
        "buyer_tax_id": None,
        "currency": "THB",
        "subtotal": 1000.0,
        "vat_amount": 70.0,
        "grand_total": 1200.0,  # Wrong!
        "line_items": [
            {"description": "รายการ 1", "quantity": 1, "unit_price": 500.0, "amount": 500.0}
        ],
    }
    raw = f"<json>{json.dumps(payload)}</json>"
    _, reasons, _ = check_distilled_record(raw, SCHEMA, max_year=2026)
    assert "missing_think_block" in reasons
    assert any(r.startswith("issue_date_out_of_range:") for r in reasons)
    assert "arithmetic_subtotal_plus_vat_mismatch" in reasons
    assert "arithmetic_line_items_sum_mismatch" in reasons
