"""Deterministic Thai text, date, company name, and number normalization.

Refs:
  - PyThaiNLP normalize(): https://pythainlp.org/
  - Unicode NFC: Python stdlib `unicodedata.normalize`
"""

from __future__ import annotations

import datetime as dt
import re
import unicodedata
from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from typing import Any

try:
    from pythainlp.util import normalize as pythainlp_normalize
except ImportError:
    pythainlp_normalize = None

THAI_DIGIT_TABLE = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
ZERO_WIDTH_CHARS_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
WHITESPACE_RE = re.compile(r"\s+")
NON_DIGIT_RE = re.compile(r"\D+")
CURRENCY_NOISE_RE = re.compile(r"(?:฿|บาท|THB|USD|EUR|,|\s)+", re.IGNORECASE)
MISSING_VALUES = {"", "-", "--", "n/a", "na", "none", "null", "ไม่มี", "ไม่ระบุ"}

THAI_MONTHS: dict[str, int] = {
    "ม.ค.": 1,
    "มค": 1,
    "มกราคม": 1,
    "ก.พ.": 2,
    "กพ": 2,
    "กุมภาพันธ์": 2,
    "มี.ค.": 3,
    "มีค": 3,
    "มีนาคม": 3,
    "เม.ย.": 4,
    "เมย": 4,
    "เมษายน": 4,
    "พ.ค.": 5,
    "พค": 5,
    "พฤษภาคม": 5,
    "มิ.ย.": 6,
    "มิย": 6,
    "มิถุนายน": 6,
    "ก.ค.": 7,
    "กค": 7,
    "กรกฎาคม": 7,
    "ส.ค.": 8,
    "สค": 8,
    "สิงหาคม": 8,
    "ก.ย.": 9,
    "กย": 9,
    "กันยายน": 9,
    "ต.ค.": 10,
    "ตค": 10,
    "ตุลาคม": 10,
    "พ.ย.": 11,
    "พย": 11,
    "พฤศจิกายน": 11,
    "ธ.ค.": 12,
    "ธค": 12,
    "ธันวาคม": 12,
}

COMPANY_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"บ\.?ม\.?จ\.?\s*"), "บริษัท "),
    (re.compile(r"บ\.?จ\.?ก\.?\s*"), "บริษัท "),
    (re.compile(r"ห\.?จ\.?ก\.?\s*"), "ห้างหุ้นส่วนจำกัด "),
    (re.compile(r"จ\.?ก\.?ด\.?\s*"), "จำกัด "),
    (re.compile(r"\(\s*สำนักงานใหญ่\s*\)"), "(สำนักงานใหญ่)"),
)

ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")
NUMERIC_DATE_RE = re.compile(r"^(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2,4})$")
THAI_DATE_RE = re.compile(r"^(\d{1,2})\s+([^\d\s]+)\s+(\d{2,4})$")


def normalize_missing(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = ZERO_WIDTH_CHARS_RE.sub("", value).strip()
        if cleaned.lower() in MISSING_VALUES:
            return None
        return cleaned
    return value


def _cleanup_thai_fallback(text: str) -> str:
    # Combine nikhahit + sara aa into sara am and fix swapped/duplicate tone marks.
    text = text.replace("\u0e4d\u0e32", "\u0e33")
    text = re.sub(r"([\u0e48-\u0e4b])\1+", r"\1", text)
    return re.sub(r"([\u0e48-\u0e4b])([\u0e31\u0e34-\u0e3a\u0e47])", r"\2\1", text)


def normalize_thai_text(value: Any) -> str | None:
    value = normalize_missing(value)
    if value is None:
        return None

    text = ZERO_WIDTH_CHARS_RE.sub("", str(value))
    text = unicodedata.normalize("NFC", text)
    if pythainlp_normalize is not None:
        text = pythainlp_normalize(text)
    else:
        text = _cleanup_thai_fallback(text)

    text = text.translate(THAI_DIGIT_TABLE)
    text = WHITESPACE_RE.sub(" ", text).strip()
    if text.lower() in MISSING_VALUES:
        return None
    return text


def normalize_company_name(value: Any) -> str | None:
    text = normalize_thai_text(value)
    if text is None:
        return None

    is_public_company = bool(re.search(r"บ\.?ม\.?จ\.?", text))
    is_private_company = bool(re.search(r"บ\.?จ\.?ก\.?", text))
    for pattern, replacement in COMPANY_PATTERNS:
        text = pattern.sub(replacement, text)
    text = WHITESPACE_RE.sub(" ", text).strip()

    if is_public_company and "จำกัด (มหาชน)" not in text:
        return f"{text} จำกัด (มหาชน)"
    if is_private_company and "จำกัด" not in text:
        return f"{text} จำกัด"
    return text


def normalize_tax_id(value: Any) -> str | None:
    text = normalize_thai_text(value)
    if text is None:
        return None
    digits = NON_DIGIT_RE.sub("", text)
    return digits or None


def _convert_year_to_ce(year: int) -> int:
    # Thai documents commonly use Buddhist Era (พ.ศ.) or 2-digit BE years >= 50.
    if year >= 2400:
        return year - 543
    if 50 <= year < 100:
        return 2500 + year - 543
    if year < 50:
        return 2000 + year
    return year


def _build_iso_date(year: int, month: int, day: int, fallback: str) -> str:
    try:
        return dt.date(_convert_year_to_ce(year), month, day).isoformat()
    except ValueError:
        return fallback


def normalize_date(value: Any) -> str | None:
    text = normalize_thai_text(value)
    if text is None:
        return None

    iso_match = ISO_DATE_RE.match(text)
    if iso_match:
        return _build_iso_date(int(iso_match[1]), int(iso_match[2]), int(iso_match[3]), text)

    numeric_match = NUMERIC_DATE_RE.match(text)
    if numeric_match:
        day, month, year = int(numeric_match[1]), int(numeric_match[2]), int(numeric_match[3])
        return _build_iso_date(year, month, day, text)

    thai_match = THAI_DATE_RE.match(text)
    if thai_match:
        day = int(thai_match[1])
        month_token = thai_match[2]
        year = int(thai_match[3])
        month = THAI_MONTHS.get(month_token) or THAI_MONTHS.get(month_token.rstrip("."))
        if month is not None:
            return _build_iso_date(year, month, day, text)

    return text


def normalize_number(value: Any, decimals: int = 2) -> Decimal | None:
    value = normalize_missing(value)
    if value is None or isinstance(value, bool):
        return None

    try:
        if isinstance(value, Decimal):
            number = value
        elif isinstance(value, (int, float)):
            number = Decimal(str(value))
        else:
            cleaned = ZERO_WIDTH_CHARS_RE.sub("", str(value)).translate(THAI_DIGIT_TABLE)
            cleaned = CURRENCY_NOISE_RE.sub("", cleaned)
            number = Decimal(cleaned)
    except InvalidOperation:
        return None

    quantum = Decimal("1") if decimals == 0 else Decimal("1").scaleb(-decimals)
    return number.quantize(quantum, rounding=ROUND_HALF_UP)


def normalize_document(document: dict[str, Any]) -> dict[str, Any]:
    raw_items = document.get("line_items")
    items = raw_items if isinstance(raw_items, list) else []
    normalized_items = []
    for item in items:
        if not isinstance(item, dict):
            continue
        normalized_items.append(
            {
                "description": normalize_thai_text(item.get("description")) or "",
                "quantity": normalize_number(item.get("quantity")),
                "unit_price": normalize_number(item.get("unit_price")),
                "amount": normalize_number(item.get("amount")),
            }
        )

    doc_type = normalize_thai_text(document.get("doc_type"))
    currency = normalize_thai_text(document.get("currency"))
    return {
        "doc_type": doc_type.lower() if doc_type else None,
        "doc_number": normalize_thai_text(document.get("doc_number")),
        "issue_date": normalize_date(document.get("issue_date")),
        "seller_name": normalize_company_name(document.get("seller_name")),
        "seller_tax_id": normalize_tax_id(document.get("seller_tax_id")),
        "buyer_name": normalize_company_name(document.get("buyer_name")),
        "buyer_tax_id": normalize_tax_id(document.get("buyer_tax_id")),
        "currency": currency.upper() if currency else None,
        "subtotal": normalize_number(document.get("subtotal")),
        "vat_amount": normalize_number(document.get("vat_amount")),
        "grand_total": normalize_number(document.get("grand_total")),
        "line_items": normalized_items,
    }
