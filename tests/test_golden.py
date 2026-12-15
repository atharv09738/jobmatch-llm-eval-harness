"""Golden-set structural tests."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from evalkit.golden import load_golden, load_jobs

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "data" / "golden_cases.json"
POSTINGS = ROOT / "data" / "postings.csv"


def test_golden_set_shape() -> None:
    cases = load_golden(GOLDEN, load_jobs(POSTINGS))
    assert 40 <= len(cases) <= 60
    assert len({c.case_id for c in cases}) == len(cases)
    deal = [c for c in cases if c.forbidden_job_ids]
    assert len(deal) >= 5
    assert any(c.no_match_expected for c in cases)
    assert all(c.user_query for c in cases)


def test_every_case_has_a_label() -> None:
    cases = load_golden(GOLDEN, load_jobs(POSTINGS))
    for case in cases:
        assert case.relevant_job_ids or case.no_match_expected, case.case_id
        assert not (case.relevant & case.forbidden), case.case_id


def test_unknown_id_is_rejected(tmp_path: Path) -> None:
    payload = json.loads(GOLDEN.read_text(encoding="utf-8"))
    payload["cases"][0]["relevant_job_ids"] = ["999999"]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="unknown job ids"):
        load_golden(bad, load_jobs(POSTINGS))


def test_overlap_is_rejected(tmp_path: Path) -> None:
    payload = json.loads(GOLDEN.read_text(encoding="utf-8"))
    c = payload["cases"][0]
    c["forbidden_job_ids"] = [c["relevant_job_ids"][0]]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="both relevant and forbidden"):
        load_golden(bad, load_jobs(POSTINGS))


def test_too_few_cases_is_rejected(tmp_path: Path) -> None:
    payload = json.loads(GOLDEN.read_text(encoding="utf-8"))
    payload["cases"] = payload["cases"][:39]
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="40-60"):
        load_golden(bad, load_jobs(POSTINGS))
