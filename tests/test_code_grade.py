import json
from pathlib import Path

from jsonschema import Draft202012Validator

from siamdoc.dataset import route_submission
from siamdoc.filters import check_code_grade, expected_verdict
from siamdoc.io import anonymize_student_id
from siamdoc.metrics import evaluate_code_grade

SCHEMA = json.loads(Path("configs/schema_code_grade.json").read_text(encoding="utf-8"))


def _grade(total=8.0, verdict="pass", c1=5.0, c2=3.0):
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
                "score": c1,
                "max_score": 6.0,
                "evidence": "line 2-5",
                "feedback_th": "ถูกต้อง",
            },
            {
                "name": "edge_cases",
                "score": c2,
                "max_score": 4.0,
                "evidence": "terminal",
                "feedback_th": "ขาดเคสว่าง",
            },
        ],
        "total_score": total,
        "max_total_score": 10.0,
        "verdict": verdict,
        "overall_feedback_th": "ทำได้ดี ควรเพิ่มเคสลิสต์ว่าง",
    }


def test_schema_filter_and_verdict_gates():
    Draft202012Validator.check_schema(SCHEMA)
    ok_raw = f"<think>5+3=8.</think><json>{json.dumps(_grade())}</json>"
    parsed, reasons, _ = check_code_grade(ok_raw, SCHEMA)
    assert parsed is not None and reasons == []

    bad = _grade(total=9.0, verdict="fail", c1=7.0, c2=3.0)
    _, bad_reasons, _ = check_code_grade(f"<json>{json.dumps(bad)}</json>", SCHEMA)
    assert "missing_think_block" in bad_reasons
    assert "criterion_score_out_of_bounds:0" in bad_reasons
    assert "total_score_sum_mismatch" in bad_reasons
    assert any(r.startswith("verdict_mismatch:") for r in bad_reasons)
    assert (expected_verdict(8, 10), expected_verdict(5, 10), expected_verdict(2, 10)) == (
        "pass",
        "partial",
        "fail",
    )


def test_hybrid_router_and_anonymizer(tmp_path: Path):
    code = tmp_path / "main.py"
    code.write_text("print('hi')\n", encoding="utf-8")
    shot = tmp_path / "terminal.png"
    shot.write_bytes(b"png")

    assert route_submission({"code_path": str(code)})["input_kind"] == "code_file"
    assert route_submission({"screenshot_path": str(shot)})["input_kind"] == "screenshot"
    hybrid = route_submission({"code_path": str(code), "screenshot_path": str(shot)})
    assert hybrid["input_kind"] == "code_plus_screenshot"
    assert hybrid["image_paths"] == [shot] and "print('hi')" in hybrid["text"]

    hashed = anonymize_student_id("66010001")
    assert hashed.startswith("stu_") and "66010001" not in hashed


def test_code_grade_metrics():
    g1, g2, p2 = (
        _grade(8.0, "pass", 5.0, 3.0),
        _grade(3.0, "fail", 2.0, 1.0),
        _grade(4.0, "partial", 2.0, 2.0),
    )
    recs = [
        {
            "submission_id": "s1",
            "ground_truth": g1,
            "raw_output": f"<think>ok</think><json>{json.dumps(g1)}</json>",
        },
        {
            "submission_id": "s2",
            "ground_truth": g2,
            "raw_output": f"<think>ok</think><json>{json.dumps(p2)}</json>",
        },
    ]
    summary, errs = evaluate_code_grade(recs, SCHEMA, mode="cot_json")
    assert errs == []
    assert summary["strict_json_validity_pct"] == 100.0
    assert summary["rubric_consistency_pct"] == 100.0
    assert summary["score_mae"] == 0.5 and summary["verdict_accuracy_pct"] == 50.0
    assert summary["qwk"] is not None
