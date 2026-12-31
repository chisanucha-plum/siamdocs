from decimal import Decimal

from eval.normalizer import (
    normalize_company_name,
    normalize_date,
    normalize_document,
    normalize_number,
    normalize_tax_id,
    normalize_thai_text,
)


def test_thai_text_normalizes_digits_zero_width_and_sara_am():
    raw = "เลขที่\u200b  น\u0e4d\u0e32เข้า\u00a0๑๒๓๔"
    assert normalize_thai_text(raw) == "เลขที่ นำเข้า 1234"


def test_thai_text_handles_missing_sentinels():
    for sentinel in ("", " ", "-", "N/A", "ไม่มี", "null"):
        assert normalize_thai_text(sentinel) is None


def test_company_name_normalizes_abbreviations():
    assert normalize_company_name("บจก. สยามด็อก") == "บริษัท สยามด็อก จำกัด"
    assert normalize_company_name("บ.จ.ก. สยามด็อก จำกัด") == "บริษัท สยามด็อก จำกัด"
    assert normalize_company_name("บมจ. สยามด็อก") == "บริษัท สยามด็อก จำกัด (มหาชน)"
    assert normalize_company_name("หจก. เอ บี ซี") == "ห้างหุ้นส่วนจำกัด เอ บี ซี"


def test_tax_id_strips_formatting_and_keeps_wrong_length():
    assert normalize_tax_id("0-1055-61001-23-4") == "0105561001234"
    assert normalize_tax_id("๐๑๐๕๕-๖๑๐๐๑-๒๓-๔") == "0105561001234"
    assert normalize_tax_id("12345") == "12345"
    assert normalize_tax_id("-") is None


def test_date_converts_buddhist_era_and_thai_months():
    assert normalize_date("15/03/2569") == "2026-03-15"
    assert normalize_date("15 มี.ค. 69") == "2026-03-15"
    assert normalize_date("15 มีนาคม 2569") == "2026-03-15"
    assert normalize_date("2026-03-15") == "2026-03-15"
    assert normalize_date("๑๕/๐๓/๒๕๖๙") == "2026-03-15"
    assert normalize_date("N/A") is None


def test_number_parses_currency_and_thai_digits():
    assert normalize_number("฿1,250.5") == Decimal("1250.50")
    assert normalize_number("๑,๐๐๐.๐๐๕ บาท") == Decimal("1000.01")
    assert normalize_number("THB 99") == Decimal("99.00")
    assert normalize_number("-") is None


def test_normalize_document_full():
    doc = {
        "doc_type": "TAX_INVOICE",
        "doc_number": "INV-๐๑",
        "issue_date": "15 มี.ค. 69",
        "seller_name": "บจก. ทดสอบ",
        "seller_tax_id": "0-1055-61001-23-4",
        "buyer_name": "-",
        "buyer_tax_id": "ไม่มี",
        "currency": "thb",
        "subtotal": "1,000.00",
        "vat_amount": "70 บาท",
        "grand_total": 1070,
        "line_items": [
            {
                "description": "สินค้า\u200b A",
                "quantity": "2",
                "unit_price": "500.0",
                "amount": "1,000",
            }
        ],
    }
    norm = normalize_document(doc)
    assert norm["doc_type"] == "tax_invoice"
    assert norm["doc_number"] == "INV-01"
    assert norm["issue_date"] == "2026-03-15"
    assert norm["seller_name"] == "บริษัท ทดสอบ จำกัด"
    assert norm["buyer_name"] is None
    assert norm["buyer_tax_id"] is None
    assert norm["currency"] == "THB"
    assert norm["grand_total"] == Decimal("1070.00")
    assert norm["line_items"][0]["description"] == "สินค้า A"
