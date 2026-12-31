import json
from decimal import Decimal
from pathlib import Path

import torch
from jsonschema import Draft202012Validator

from scripts.split import audit_splits, split_by_group
from siamdoc.dataset import make_collator
from siamdoc.filters import check_thai_doc, is_valid_thai_tax_id, parse_and_validate
from siamdoc.metrics import evaluate_thai_doc, score_line_items
from siamdoc.normalizer import (
    normalize_company_name,
    normalize_date,
    normalize_document,
    normalize_number,
    normalize_tax_id,
    normalize_thai_text,
)

SCHEMA = json.loads(Path("configs/schema_doc.json").read_text(encoding="utf-8"))


def _thai_id(prefix12: str) -> str:
    total = sum(int(prefix12[i]) * (13 - i) for i in range(12))
    return f"{prefix12}{(11 - total % 11) % 10}"


def _sample_doc(tax_id: str | None = None):
    return {
        "doc_type": "tax_invoice",
        "doc_number": "INV-001",
        "issue_date": "2026-03-15",
        "seller_name": "บริษัท สยามด็อก จำกัด",
        "seller_tax_id": tax_id or _thai_id("010555600123"),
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


def test_normalizer_thai_dates_numbers_and_entities():
    assert normalize_thai_text("เลขที่\u200b  น\u0e4d\u0e32เข้า\u00a0๑๒๓๔") == "เลขที่ นำเข้า 1234"
    assert normalize_thai_text("ไม่มี") is None
    assert normalize_company_name("บจก. สยามด็อก") == "บริษัท สยามด็อก จำกัด"
    assert normalize_company_name("บมจ. สยามด็อก") == "บริษัท สยามด็อก จำกัด (มหาชน)"
    assert normalize_company_name("หจก. เอ บี ซี") == "ห้างหุ้นส่วนจำกัด เอ บี ซี"
    assert normalize_tax_id("๐๑๐๕๕-๖๑๐๐๑-๒๓-๔") == "0105561001234"
    assert normalize_tax_id("12345") == "12345"
    assert normalize_date("15/03/2569") == "2026-03-15"
    assert normalize_date("15 มี.ค. 69") == "2026-03-15"
    assert normalize_date("๑๕/๐๓/๒๕๖๙") == "2026-03-15"
    assert normalize_number("฿1,250.5") == Decimal("1250.50")
    assert normalize_number("๑,๐๐๐.๐๐๕ บาท") == Decimal("1000.01")
    norm = normalize_document({**_sample_doc(), "buyer_name": "-", "seller_name": "บจก. ทดสอบ"})
    assert norm["buyer_name"] is None and norm["seller_name"] == "บริษัท ทดสอบ จำกัด"


def test_schema_and_filter_gates():
    Draft202012Validator.check_schema(SCHEMA)
    doc = _sample_doc()
    assert list(Draft202012Validator(SCHEMA).iter_errors(doc)) == []
    assert list(Draft202012Validator(SCHEMA).iter_errors({**doc, "extra": 1})) != []
    assert is_valid_thai_tax_id(doc["seller_tax_id"]) is True
    assert is_valid_thai_tax_id("0105556001230") is False

    ok_raw = f"<think>Verified.</think><json>{json.dumps(doc)}</json>"
    parsed, reasons, warnings = check_thai_doc(ok_raw, SCHEMA, max_year=2026)
    assert parsed is not None and reasons == [] and warnings == []

    bad = {**doc, "issue_date": "2569-03-15", "grand_total": 999.0}
    _, bad_reasons, _ = check_thai_doc(f"<json>{json.dumps(bad)}</json>", SCHEMA, max_year=2026)
    assert "missing_think_block" in bad_reasons
    assert any(r.startswith("issue_date_out_of_range:") for r in bad_reasons)
    assert "arithmetic_subtotal_plus_vat_mismatch" in bad_reasons

    _, fence_errs = parse_and_validate(f"```json\n{json.dumps(doc)}\n```", SCHEMA)
    assert "markdown_fence_inside_json" in fence_errs


def test_hungarian_line_items_and_end_to_end_eval():
    gt = _sample_doc()
    pred = {**gt, "seller_name": "บจก. สยามด็อก", "grand_total": 321.005}
    pred["line_items"] = list(reversed(gt["line_items"]))
    assert score_line_items([gt], [pred])["f1"] == 1.0
    recs = [
        {
            "doc_id": "d1",
            "ground_truth": gt,
            "raw_output": f"<think>ok</think><json>{json.dumps(pred)}</json>",
        }
    ]
    summary, errs = evaluate_thai_doc(recs, SCHEMA, mode="cot_json")
    assert errs == []
    assert summary["strict_json_validity_pct"] == 100.0
    assert summary["header_micro_f1_pct"] == 100.0
    assert summary["line_item_f1_pct"] == 100.0


def test_template_split_and_leakage_audit():
    doc_types = ("tax_invoice", "receipt", "delivery_note")
    records = [
        {
            "doc_id": f"d_{t}_{p}",
            "image_path": f"missing_{t}_{p}.png",
            "doc_type": doc_types[t % 3],
            "template_id": f"tpl_{t:03d}",
        }
        for t in range(60)
        for p in range(10)
    ]
    splits = split_by_group(records, group_key="template_id", stratify_key="doc_type", seed=42)
    audit = audit_splits(splits, check_hashes=False, max_class_drift=0.05)
    assert audit["zero_group_overlap"] is True
    assert audit["class_balance_pass"] is True
    assert sum(len(v) for v in splits.values()) == len(records)

    leaky = {
        "train": [{"template_id": "tpl_0", "doc_type": "receipt"}],
        "val": [{"template_id": "tpl_0", "doc_type": "receipt"}],
        "test": [{"template_id": "tpl_1", "doc_type": "receipt"}],
    }
    assert audit_splits(leaky, check_hashes=False)["zero_group_overlap"] is False


def test_collator_masks_expanded_image_tokens_and_rejects_overflow():
    class FakeTokenizer:
        pad_token_id = 0

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            if text == "<|im_start|>assistant\n":
                return [90, 91]
            raise AssertionError(f"Unexpected marker: {text!r}")

    class FakeProcessor:
        tokenizer = FakeTokenizer()

        def apply_chat_template(
            self, messages, tokenize: bool = False, add_generation_prompt: bool = False
        ) -> str:
            if len(messages) == 1:
                base = "<|im_start|>user\nx<|im_end|>\n"
                return base + "<|im_start|>assistant\n" if add_generation_prompt else base
            return "full"

        def __call__(self, text, images=None, padding=True, truncation=False, return_tensors="pt"):
            assert truncation is False
            # Simulate expanded <|image_pad|> tokens (77), header [90, 91], and answer tokens.
            return {
                "input_ids": torch.tensor(
                    [
                        [1, 77, 77, 77, 77, 2, 90, 91, 10, 11, 12, 0],
                        [0, 1, 77, 77, 77, 2, 90, 91, 13, 14, 15, 16],
                    ]
                )
            }

    collator = make_collator(FakeProcessor(), max_seq_length=32)
    batch = [
        {"messages": [{"role": "user"}], "images": []},
        {"messages": [{"role": "user"}], "images": []},
    ]
    output = collator(batch)
    assert output["labels"][0].tolist() == [
        -100,
        -100,
        -100,
        -100,
        -100,
        -100,
        -100,
        -100,
        10,
        11,
        12,
        -100,
    ]
    assert output["labels"][1].tolist() == [
        -100,
        -100,
        -100,
        -100,
        -100,
        -100,
        -100,
        -100,
        13,
        14,
        15,
        16,
    ]

    tight_collator = make_collator(FakeProcessor(), max_seq_length=8)
    try:
        tight_collator(batch)
    except ValueError as exc:
        assert "max_seq_length" in str(exc)
    else:
        raise AssertionError("Expected ValueError when sequence exceeds max_seq_length")
