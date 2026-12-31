import json
from pathlib import Path

from jsonschema import Draft202012Validator

SCHEMA = json.loads(Path("configs/schema.json").read_text(encoding="utf-8"))


def _valid_doc():
    return {
        "doc_type": "tax_invoice",
        "doc_number": "INV-2026-001",
        "issue_date": "2026-03-15",
        "seller_name": "บริษัท สยามด็อก จำกัด",
        "seller_tax_id": "0105556001235",
        "buyer_name": "บริษัท ลูกค้า จำกัด",
        "buyer_tax_id": None,
        "currency": "THB",
        "subtotal": 1000.0,
        "vat_amount": 70.0,
        "grand_total": 1070.0,
        "line_items": [
            {"description": "บริการออกแบบ", "quantity": 1, "unit_price": 1000.0, "amount": 1000.0}
        ],
    }


def test_schema_accepts_valid_document():
    Draft202012Validator.check_schema(SCHEMA)
    assert list(Draft202012Validator(SCHEMA).iter_errors(_valid_doc())) == []


def test_schema_rejects_extra_keys():
    doc = _valid_doc()
    doc["unexpected_key"] = "oops"
    assert list(Draft202012Validator(SCHEMA).iter_errors(doc)) != []


def test_schema_rejects_bad_tax_id_and_buddhist_year():
    doc = _valid_doc()
    doc["seller_tax_id"] = "12345"
    doc["issue_date"] = "15/03/2569"
    errors = list(Draft202012Validator(SCHEMA).iter_errors(doc))
    assert len(errors) == 2
