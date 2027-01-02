"""PDPA anonymization helper for student identifiers."""

from __future__ import annotations

import hashlib


def anonymize_student_id(raw_student_id: str, salt: str = "siamdoc") -> str:
    digest = hashlib.sha256(f"{salt}:{raw_student_id.strip()}".encode()).hexdigest()
    return f"stu_{digest[:12]}"
