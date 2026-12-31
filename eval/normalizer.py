"""Deterministic Thai/date/number normalizer run before F1 scoring.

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
    from pythainlp.util import normalize as _pythainlp_normalize
except ImportError:
    _pythainlp_normalize = None

THAI_DIGITS = str.maketrans("๐๑๒๓๔๕๖๗๘๙", "0123456789")
ZW_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
WS_RE = re.compile(r"\s+")
NON_DIGIT_RE = re.compile(r"\D+")
CURRENCY_RE = re.compile(r"(?:฿|บาท|THB|USD|EUR|,|\s)+", re.IGNORECASE)
MISSING = {"", "-", "--", "n/a", "na", "none", "null", "ไม่มี", "ไม่ระบุ"}

THAI_MONTHS = {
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
_CORP_SUBS = (
    (re.compile(r"บ\.?ม\.?จ\.?\s*"), "บริษัท "),
    (re.compile(r"บ\.?จ\.?ก\.?\s*"), "บริษัท "),
    (re.compile(r"ห\.?จ\.?ก\.?\s*"), "ห้างหุ้นส่วนจำกัด "),
    (re.compile(r"จ\.?ก\.?ด\.?\s*"), "จำกัด "),
    (re.compile(r"\(\s*สำนักงานใหญ่\s*\)"), "(สำนักงานใหญ่)"),
)
_ISO_DATE_RE = re.compile(r"^(\d{4})-(\d{1,2})-(\d{1,2})$")
_NUM_DATE_RE = re.compile(r"^(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{2,4})$")
_TH_DATE_RE = re.compile(r"^(\d{1,2})\s+([^\d\s]+)\s+(\d{2,4})$")


def normalize_missing(value: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        s = ZW_RE.sub("", value).strip()
        return None if s.lower() in MISSING else s
    return value


def _thai_cleanup_fallback(text: str) -> str:
    text = text.replace("\u0e4d\u0e32", "\u0e33")
    text = re.sub(r"([\u0e48-\u0e4b])\1+", r"\1", text)
    return re.sub(r"([\u0e48-\u0e4b])([\u0e31\u0e34-\u0e3a\u0e47])", r"\2\1", text)


def normalize_thai_text(value: Any) -> str | None:
    value = normalize_missing(value)
    if value is None:
        return None
    text = unicodedata.normalize("NFC", ZW_RE.sub("", str(value)))
    text = _pythainlp_normalize(text) if _pythainlp_normalize else _thai_cleanup_fallback(text)
    text = WS_RE.sub(" ", text.translate(THAI_DIGITS)).strip()
    return None if text.lower() in MISSING else text


def normalize_company_name(value: Any) -> str | None:
    text = normalize_thai_text(value)
    if text is None:
        return None
    is_pub = bool(re.search(r"บ\.?ม\.?จ\.?", text))
    is_priv = bool(re.search(r"บ\.?จ\.?ก\.?", text))
    for pat, repl in _CORP_SUBS:
        text = pat.sub(repl, text)
    text = WS_RE.sub(" ", text).strip()
    if is_pub and "จำกัด (มหาชน)" not in text:
        return f"{text} จำกัด (มหาชน)"
    if is_priv and "จำกัด" not in text:
        return f"{text} จำกัด"
    return text


def normalize_tax_id(value: Any) -> str | None:
    text = normalize_thai_text(value)
    if text is None:
        return None
    return NON_DIGIT_RE.sub("", text) or None


def _to_ce_year(year: int) -> int:
    if year >= 2400:
        return year - 543
    return (2500 + year - 543) if 50 <= year < 100 else (2000 + year if year < 50 else year)


def _safe_iso_date(year: int, month: int, day: int, fallback: str) -> str:
    try:
        return dt.date(_to_ce_year(year), month, day).isoformat()
    except ValueError:
        return fallback


def normalize_date(value: Any) -> str | None:
    text = normalize_thai_text(value)
    if text is None:
        return None
    if m := _ISO_DATE_RE.match(text):
        return _safe_iso_date(int(m[1]), int(m[2]), int(m[3]), text)
    if m := _NUM_DATE_RE.match(text):
        return _safe_iso_date(int(m[3]), int(m[2]), int(m[1]), text)
    if m := _TH_DATE_RE.match(text):
        month = THAI_MONTHS.get(m[2]) or THAI_MONTHS.get(m[2].rstrip("."))
        if month:
            return _safe_iso_date(int(m[3]), month, int(m[1]), text)
    return text


def normalize_number(value: Any, decimals: int = 2) -> Decimal | None:
    value = normalize_missing(value)
    if value is None or isinstance(value, bool):
        return None
    try:
        num = (
            value
            if isinstance(value, Decimal)
            else Decimal(
                str(value)
                if isinstance(value, (int, float))
                else CURRENCY_RE.sub("", ZW_RE.sub("", str(value)).translate(THAI_DIGITS))
            )
        )
    except InvalidOperation:
        return None
    quant = Decimal("1") if decimals == 0 else Decimal("1").scaleb(-decimals)
    return num.quantize(quant, rounding=ROUND_HALF_UP)


def normalize_document(doc: dict[str, Any]) -> dict[str, Any]:
    raw_items = doc.get("line_items") if isinstance(doc.get("line_items"), list) else []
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
        "line_items": [
            {
                "description": normalize_thai_text(i.get("description")) or "",
                "quantity": normalize_number(i.get("quantity")),
                "unit_price": normalize_number(i.get("unit_price")),
                "amount": normalize_number(i.get("amount")),
            }
            for i in raw_items
            if isinstance(i, dict)
        ],
    }
