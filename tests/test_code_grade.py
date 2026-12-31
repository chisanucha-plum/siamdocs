import json
from pathlib import Path

from jsonschema import Draft202012Validator

from siamdoc.dataset import route_submission
from siamdoc.filters import check_code_grade, expected_verdict
from siamdoc.io import anonymize_student_id
from siamdoc.metrics import evaluate_code_grade

SCHEMA = json.loads(Path("configs/schema_code_grade.json").read_text(encoding="utf-8"))


def _make_grade(
    total_score: float = 8.0,
    verdict: str = "pass",
    correctness_score: float = 5.0,
    edge_case_score: float = 3.0,
):
    return {
        "assignment_id": "hw_01_loops",
        "language": "python",
        "input_kind": "code_plus_screenshot",
        "student_code_summary": "Loops over input list and prints even numbers.",
        "detected_bugs": [
            {"type": "edge_case", "location": "line 4", "description_th": "ไม่รองรับลิสต์ว่าง"}
        ],
        "criteria": [
            {
                "name": "correctness",
                "score": correctness_score,
                "max_score": 6.0,
                "evidence": "line 2-5",
                "feedback_th": "ถูกต้อง",
            },
            {
                "name": "edge_cases",
                "score": edge_case_score,
                "max_score": 4.0,
                "evidence": "terminal",
                "feedback_th": "ขาดเคสว่าง",
            },
        ],
        "total_score": total_score,
        "max_total_score": 10.0,
        "verdict": verdict,
        "overall_feedback_th": "ทำได้ดี ควรเพิ่มเคสลิสต์ว่าง",
    }


def test_schema_filter_and_verdict_gates():
    Draft202012Validator.check_schema(SCHEMA)
    valid_raw = f"<think>5+3=8.</think><json>{json.dumps(_make_grade())}</json>"
    parsed, reasons, _ = check_code_grade(valid_raw, SCHEMA)
    assert parsed is not None
    assert reasons == []

    invalid_grade = _make_grade(
        total_score=9.0, verdict="fail", correctness_score=7.0, edge_case_score=3.0
    )
    _, bad_reasons, _ = check_code_grade(f"<json>{json.dumps(invalid_grade)}</json>", SCHEMA)
    assert "missing_think_block" in bad_reasons
    assert "criterion_score_out_of_bounds:0" in bad_reasons
    assert "total_score_sum_mismatch" in bad_reasons
    assert any(reason.startswith("verdict_mismatch:") for reason in bad_reasons)

    assert expected_verdict(8, 10) == "pass"
    assert expected_verdict(5, 10) == "partial"
    assert expected_verdict(2, 10) == "fail"


def test_hybrid_router_and_anonymizer(tmp_path: Path):
    code_file = tmp_path / "main.py"
    code_file.write_text("print('hi')\n", encoding="utf-8")
    screenshot_file = tmp_path / "terminal.png"
    screenshot_file.write_bytes(b"png")

    assert route_submission({"code_path": str(code_file)})["input_kind"] == "code_file"
    assert route_submission({"screenshot_path": str(screenshot_file)})["input_kind"] == "screenshot"

    hybrid = route_submission(
        {"code_path": str(code_file), "screenshot_path": str(screenshot_file)}
    )
    assert hybrid["input_kind"] == "code_plus_screenshot"
    assert hybrid["image_paths"] == [screenshot_file]
    assert "print('hi')" in hybrid["text"]

    hashed_id = anonymize_student_id("66010001")
    assert hashed_id.startswith("stu_")
    assert "66010001" not in hashed_id


def test_code_grade_metrics():
    expected_first = _make_grade(
        total_score=8.0, verdict="pass", correctness_score=5.0, edge_case_score=3.0
    )
    expected_second = _make_grade(
        total_score=3.0, verdict="fail", correctness_score=2.0, edge_case_score=1.0
    )
    predicted_second = _make_grade(
        total_score=4.0, verdict="partial", correctness_score=2.0, edge_case_score=2.0
    )

    records = [
        {
            "submission_id": "s1",
            "ground_truth": expected_first,
            "raw_output": f"<think>ok</think><json>{json.dumps(expected_first)}</json>",
        },
        {
            "submission_id": "s2",
            "ground_truth": expected_second,
            "raw_output": f"<think>ok</think><json>{json.dumps(predicted_second)}</json>",
        },
    ]
    summary, errors = evaluate_code_grade(records, SCHEMA, mode="cot_json")
    assert errors == []
    assert summary["strict_json_validity_pct"] == 100.0
    assert summary["rubric_consistency_pct"] == 100.0
    assert summary["score_mae"] == 0.5
    assert summary["verdict_accuracy_pct"] == 50.0
    assert summary["qwk"] is not None
