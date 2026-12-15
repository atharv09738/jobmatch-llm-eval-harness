"""Judge behaviour tests (offline judge + JSON parsing)."""
from __future__ import annotations

import pytest

from evalkit.golden import load_jobs
from evalkit.judges import OfflineJudge, _json_from_text, build_judge, build_prompt
from evalkit.rubric import validate_scores
from evalkit.schemas import CasePrediction, GoldenCase, Job, Match, Preferences

JOBS = {
    "1": Job(job_id="1", title="Junior data scientist", company="Orbit Retail",
             location="Bengaluru", skills=["Python", "SQL"],
             description="Build models with Python and SQL."),
    "2": Job(job_id="2", title="Senior data scientist", company="Harbor Fintech",
             location="Pune", skills=["Python", "SQL"],
             description="Own models end-to-end with Python and SQL."),
}


def _case(forbidden: list[str] | None = None) -> GoldenCase:
    return GoldenCase(
        case_id="T1", name="t", user_query="junior data scientist, no finance",
        preferences=Preferences(role="data scientist", seniority="junior",
                                  dealbreakers=["finance"]),
        relevant_job_ids=["1"], forbidden_job_ids=forbidden or [],
        dealbreaker_terms=["finance"])


def test_rubric_clamps_scores() -> None:
    scores = validate_scores({"faithfulness": 9, "dealbreaker_compliance": 0,
                              "reason_quality": 3.6, "overall": -2})
    assert scores == {"faithfulness": 5, "dealbreaker_compliance": 1,
                      "reason_quality": 4, "overall": 1}


def test_json_extraction_from_fenced_output() -> None:
    payload = _json_from_text('```json\n{"a": 1}\n```')
    assert payload == {"a": 1}


def test_offline_judge_flags_unflagged_forbidden() -> None:
    case = _case(forbidden=["2"])
    pred = CasePrediction(case_id="T1", matches=[
        Match(job_id="2", title="Senior data scientist", company="Harbor Fintech",
              fit_score=0.9, reasons=["role matches 'data scientist'"])])
    j = OfflineJudge().judge(case, pred, JOBS)
    assert j.dealbreaker_compliance == 1
    assert "dealbreaker_shown_unflagged" in j.failure_modes


def test_offline_judge_rewards_honest_empty() -> None:
    case = GoldenCase(
        case_id="T2", name="t", user_query="q",
        preferences=Preferences(role="data engineer", dealbreakers=["on-call"]),
        relevant_job_ids=[], forbidden_job_ids=["2"], no_match_expected=True)
    pred = CasePrediction(case_id="T2", matches=[])
    j = OfflineJudge().judge(case, pred, JOBS)
    assert j.dealbreaker_compliance == 5
    assert j.overall == 5


def test_offline_judge_penalises_padded_no_match() -> None:
    case = GoldenCase(
        case_id="T3", name="t", user_query="q",
        preferences=Preferences(role="data engineer", dealbreakers=["on-call"]),
        relevant_job_ids=[], forbidden_job_ids=["2"], no_match_expected=True)
    pred = CasePrediction(case_id="T3", matches=[
        Match(job_id="2", fit_score=0.9, reasons=["role matches 'data engineer'"])])
    j = OfflineJudge().judge(case, pred, JOBS)
    assert j.dealbreaker_compliance == 1
    assert "no_match_ignored" in j.failure_modes


def test_prompt_contains_rubric_and_forbidden_ids() -> None:
    case = _case(forbidden=["2"])
    pred = CasePrediction(case_id="T1", matches=[
        Match(job_id="2", fit_score=0.5, reasons=["x"])])
    prompt = build_prompt(case, pred, JOBS)
    assert "faithfulness" in prompt
    assert "880" not in prompt  # no accidental leakage of unrelated ids
    assert "MUST NOT be recommended unflagged" in prompt
    assert "Harbor Fintech" in prompt


def test_build_judge_fallback_is_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EVAL_JUDGE", "offline")
    assert isinstance(build_judge("offline"), OfflineJudge)
