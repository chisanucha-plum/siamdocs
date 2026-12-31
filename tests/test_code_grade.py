import json
from pathlib import Path

from jsonschema import Draft202012Validator

from data.scripts.code_grade_input import anonymize_student_id, build_submission_input
from data.scripts.filter_code_grade import check_code_grade_record, expected_verdict
from eval.metrics_code_grade import evaluate_code_grade_predictions

SCHEMA = json.loads(Path("configs/schema_code_grade.json").read_text(encoding="utf-8"))


def _valid_grade(total=8.0, max_total=10.0, verdict="pass", c1=5.0, c2=3.0):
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
                "feedback_th": "ตรรกะหลักถูกต้อง",
            },
            {
                "name": "edge_cases",
                "score": c2,
                "max_score": 4.0,
                "evidence": "terminal screenshot",
                "feedback_th": "ขาดกรณีลิสต์ว่าง",
            },
        ],
        "total_score": total,
        "max_total_score": max_total,
        "verdict": verdict,
        "overall_feedback_th": "ทำได้ดี ควรเพิ่มการตรวจกรณีข้อมูลว่าง",
    }


def test_schema_code_grade_valid():
    Draft202012Validator.check_schema(SCHEMA)
    assert list(Draft202012Validator(SCHEMA).iter_errors(_valid_grade())) == []


def test_filter_accepts_consistent_grade_and_catches_bad_sum_and_verdict():
    good_raw = (
        f"<think>Traced output and summed 5+3=8.</think><json>{json.dumps(_valid_grade())}</json>"
    )
    parsed, reasons = check_code_grade_record(good_raw, SCHEMA)
    assert parsed is not None
    assert reasons == []

    bad_payload = _valid_grade(total=9.0, verdict="fail", c1=7.0, c2=3.0)
    bad_raw = f"<json>{json.dumps(bad_payload)}</json>"
    _, bad_reasons = check_code_grade_record(bad_raw, SCHEMA)
    assert "missing_think_block" in bad_reasons
    assert "criterion_score_out_of_bounds:0" in bad_reasons
    assert "total_score_sum_mismatch" in bad_reasons
    assert any(r.startswith("verdict_mismatch:") for r in bad_reasons)
    assert expected_verdict(8.0, 10.0) == "pass"
    assert expected_verdict(5.0, 10.0) == "partial"
    assert expected_verdict(2.0, 10.0) == "fail"


def test_hybrid_input_router_and_anonymizer(tmp_path: Path):
    code_file = tmp_path / "main.py"
    code_file.write_text("print('hi')\n", encoding="utf-8")
    shot = tmp_path / "terminal.png"
    shot.write_bytes(b"png")

    r_code = build_submission_input({"code_path": str(code_file), "rubric": "10 pts"})
    assert r_code["input_kind"] == "code_file"
    assert r_code["image_paths"] == []
    assert "print('hi')" in r_code["text"]

    r_shot = build_submission_input({"screenshot_path": str(shot)})
    assert r_shot["input_kind"] == "screenshot"
    assert r_shot["image_paths"] == [shot]

    r_hybrid = build_submission_input({"code_path": str(code_file), "screenshot_path": str(shot)})
    assert r_hybrid["input_kind"] == "code_plus_screenshot"
    assert r_hybrid["image_paths"] == [shot]
    assert "print('hi')" in r_hybrid["text"]

    hashed = anonymize_student_id("66010001")
    assert hashed.startswith("stu_") and "66010001" not in hashed


def test_evaluate_code_grade_metrics():
    g1 = _valid_grade(total=8.0, verdict="pass", c1=5.0, c2=3.0)
    g2 = _valid_grade(total=3.0, verdict="fail", c1=2.0, c2=1.0)
    p2 = _valid_grade(total=4.0, verdict="partial", c1=2.0, c2=2.0)

    records = [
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
    summary, errors = evaluate_code_grade_predictions(records, SCHEMA, mode="cot_json")
    assert errors == []
    assert summary["strict_json_validity_pct"] == 100.0
    assert summary["rubric_consistency_pct"] == 100.0
    assert summary["score_mae"] == 0.5
    assert summary["qwk"] is not None
    assert summary["verdict_accuracy_pct"] == 50.0
