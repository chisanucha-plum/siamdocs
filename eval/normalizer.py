"""Deterministic normalization rules for Thai financial documents before F1 scoring."""

from __future__ import annotations

import datetime as dt
import re
import unicodedata
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from typing import Any

try:
    from pythainlp.util import normalize as _pythainlp_normalize
except ImportError:
    _pythainlp_normalize = None

THAI_DIGITS_MAP = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
MULTI_SPACE_RE = re.compile(r"\s+")
NON_DIGIT_RE = re.compile(r"\D+")
CURRENCY_NOISE_RE = re.compile(r"(?:฿|บาท|THB|thb|USD|usd|EUR|eur|,|\s)+")

MISSING_SENTINELS = {"", "-", "--", "n/a", "na", "none", "null", "ไม่มี", "ไม่ระบุ"}

THAI_MONTHS: dict[str, int] = {
    "ม.ค.": 1, "มค": 1, "มกราคม": 1,
    "ก.พ.": 2, "กพ": 2, "กุมภาพันธ์": 2,
    "มี.ค.": 3, "มีค": 3, "มีนาคม": 3,
    "เม.ย.": 4, "เมย": 4, "เมษายน": 4,
    "พ.ค.": 5, "พค": 5, "พฤษภาคม": 5,
    "มิ.ย.": 6, "มิย": 6, "มิถุนายน": 6,
    "ก.ค.": 7, "กค": 7, "กรกฎาคม": 7,
    "ส.ค.": 8, "สค": 8, "สิงหาคม": 8,
    "ก.ย.": 9, "กย": 9, "กันยายน": 9,
    "ต.ค.": 10, "ตค": 10, "ตุลาคม": 10,
    "พ.ย.": 11, "พย": 11, "พฤศจิกายน": 11,
    "ธ.ค.": 12, "ธค": 12, "ธันวาคม": 12,
}

# Pre-compile regexes for company prefixes/suffixes (order matters: longer forms first)
_COMPANY_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"บ\.?ม\.?จ\.?\s*"), "บริษัท "),
    (re.compile(r"บ\.?จ\.?ก\.?\s*"), "บริษัท "),
    (re.compile(r"ห\.?จ\.?ก\.?\s*"), "ห้างหุ้นส่วนจำกัด "),
    (re.compile(r"จ\.?ก\.?ด\.?\s*"), "จำกัด "),
    (re.compile(r"\(\s*สำนักงานใหญ่\s*\)"), "(สำนักงานใหญ่)"),
]

_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")
_NUMERIC_DATE_RE = re.compile(r"^(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2,4})$")
_THAI_TEXT_DATE_RE = re.compile(r"^(\d{1,2})\s+([^\d\s]+)\s+(\d{2,4})$")


def normalize_missing(value: Any) -> Any:
    """Convert known empty/missing string sentinels to None."""
    if value is None:
        return None
    if isinstance(value, str):
        stripped = ZERO_WIDTH_RE.sub("", value).strip()
        if stripped.lower() in MISSING_SENTINELS:
            return None
        return stripped
    return value


def _thai_reorder_fallback(text: str) -> str:
    """Minimal Thai script cleanup when pythainlp is not installed."""
    # Combine nikhahit + sara aa -> sara am (already mostly handled by NFC, safeguard)
    text = text.replace("\u0e4d\u0e32", "\u0e33")
    # Collapse duplicate identical tone marks (\u0e48-\u0e4b)
    text = re.sub(r"([\u0e48-\u0e4b])\1+", r"\1", text)
    # Reorder tone mark written before upper/lower vowel (\u0e31, \u0e34-\u0e3a, \u0e47)
    text = re.sub(r"([\u0e48-\u0e4b])([\u0e31\u0e34-\u0e3a\u0e47])", r"\2\1", text)
    return text


def normalize_thai_text(value: Any) -> str | None:
    """Apply NFC, zero-width stripping, Thai vowel/tone normalization, Arabic digits, and whitespace collapse."""
    value = normalize_missing(value)
    if value is None:
        return None
    text = str(value)
    text = ZERO_WIDTH_RE.sub("", text)
    text = unicodedata.normalize("NFC", text)
    if _pythainlp_normalize is not None:
        text = _pythainlp_normalize(text)
    else:
        text = _thai_reorder_fallback(text)
    text = text.translate(THAI_DIGITS_MAP)
    text = MULTI_SPACE_RE.sub(" ", text).strip()
    return text if text.lower() not in MISSING_SENTINELS else None


def normalize_company_name(value: Any) -> str | None:
    """Normalize Thai legal entity abbreviations into canonical forms."""
    text = normalize_thai_text(value)
    if text is None:
        return None
    is_public = bool(re.search(r"บ\.?ม\.?จ\.?", text))
    is_private_abbr = bool(re.search(r"บ\.?จ\.?ก\.?", text))
    for pattern, replacement in _COMPANY_REPLACEMENTS:
        text = pattern.sub(replacement, text)
    text = MULTI_SPACE_RE.sub(" ", text).strip()
    if is_public and "จำกัด (มหาชน)" not in text:
        text = f"{text} จำกัด (มหาชน)"
    elif is_private_abbr and "จำกัด" not in text:
        text = f"{text} จำกัด"
    return text


def normalize_tax_id(value: Any) -> str | None:
    """Strip dashes/spaces and convert Thai digits. Keeps stripped digits so wrong lengths fail exact match."""
    text = normalize_thai_text(value)
    if text is None:
        return None
    digits = NON_DIGIT_RE.sub("", text)
    return digits if digits else None


def _convert_year_to_ce(year: int, thai_context: bool = True) -> int:
    """Convert Buddhist Era (พ.ศ.) or 2-digit year into Christian Era (ค.ศ.)."""
    if year >= 2400:
        return year - 543
    if year < 100:
        if thai_context and year >= 50:
            return 2500 + year - 543
        return 2000 + year
    return year


def normalize_date(value: Any) -> str | None:
    """Normalize Thai/ISO/numeric dates into ISO-8601 Christian Era (YYYY-MM-DD)."""
    text = normalize_thai_text(value)
    if text is None:
        return None

    m = _ISO_DATE_RE.match(text)
    if m:
        year, month, day = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        year = _convert_year_to_ce(year, thai_context=True)
        try:
            return dt.date(year, month, day).isoformat()
        except ValueError:
            return text

    m = _NUMERIC_DATE_RE.match(text)
    if m:
        day, month, year = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
        year = _convert_year_to_ce(year, thai_context=True)
        try:
            return dt.date(year, month, day).isoformat()
        except ValueError:
            return text

    m = _THAI_TEXT_DATE_RE.match(text)
    if m:
        day = int(m.group(1))
        month_token = m.group(2).strip()
        year = int(m.group(3))
        month = THAI_MONTHS.get(month_token) or THAI_MONTHS.get(month_token.rstrip("."))
        if month is not None:
            year = _convert_year_to_ce(year, thai_context=True)
            try:
                return dt.date(year, month, day).isoformat()
            except ValueError:
                return text

    return text


def normalize_number(value: Any, decimals: int = 2) -> Decimal | None:
    """Parse Thai/formatted currency strings or numbers into quantized Decimal."""
    value = normalize_missing(value)
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        num = value
    elif isinstance(value, (int, float)):
        num = Decimal(str(value))
    else:
        cleaned = ZERO_WIDTH_RE.sub("", str(value)).translate(THAI_DIGITS_MAP).strip()
        cleaned = CURRENCY_NOISE_RE.sub("", cleaned)
        if not cleaned:
            return None
        try:
            num = Decimal(cleaned)
        except InvalidOperation:
            return None
    quant = Decimal("1") if decimals == 0 else Decimal("1").scaleb(-decimals)
    return num.quantize(quant, rounding=ROUND_HALF_UP)


def normalize_document(doc: dict[str, Any]) -> dict[str, Any]:
    """Normalize a full SiamDoc JSON document dict prior to metric computation."""
    raw_items = doc.get("line_items") or []
    norm_items: list[dict[str, Any]] = []
    if isinstance(raw_items, list):
        for item in raw_items:
            if not isinstance(item, dict):
                continue
            norm_items.append(
                {
                    "description": normalize_thai_text(item.get("description")) or "",
                    "quantity": normalize_number(item.get("quantity")),
                    "unit_price": normalize_number(item.get("unit_price")),
                    "amount": normalize_number(item.get("amount")),
                }
            )

    doc_type = normalize_thai_text(doc.get("doc_type"))
    currency = normalize_thai_text(doc.get("currency"))

    return {
        "doc_type": doc_type.lower() if doc_type else None,
        "doc_number": normalize_thai_text(doc.get("doc_number")),
        "issue_date": normalize_date(doc.get("issue_date")),
        "seller_name": normalize_company_name(doc.get("seller_name")),
        "seller_tax_id": normalize_tax_id(doc.get("seller_tax_id")),
        "buyer_name": normalize_company_name(doc.get("buyer_name")),
        "buyer_tax_id": normalize_tax_id(doc.get("buyer_tax_id")),
        "currency": currency.upper() if currency else None,
        "subtotal": normalize_number(doc.get("subtotal")),
        "vat_amount": normalize_number(doc.get("vat_amount")),
        "grand_total": normalize_number(doc.get("grand_total")),
        "line_items": norm_items,
    }
