"""System-level regression tests.

These encode the failure story: the shipped Project 1 scorer lets a
fintech-employer job through an explicit 'no fintech' dealbreaker, and the
fixed scorer drops it.
"""
from __future__ import annotations

from pathlib import Path

from evalkit.golden import load_golden, load_jobs
from evalkit.metrics import evaluate_case
from evalkit.systems import CheapLexicalSystem, FixedP1System, P1RulesSystem

ROOT = Path(__file__).resolve().parent.parent


def _cases() -> dict:
    return {c.case_id: c for c in load_golden(
        ROOT / "data" / "golden_cases.json",
        load_jobs(ROOT / "data" / "postings.csv"))}


def test_current_leaks_fintech_employer() -> None:
    case = _cases()["GC-042"]
    pred = P1RulesSystem().predict(case)
    hit = next((m for m in pred.matches if m.job_id == "880027"), None)
    assert hit is not None, "the shipped scorer should surface Harbor Fintech"
    assert not hit.has_dealbreaker_warning
    assert hit.fit_score > 0.2


def test_fixed_drops_fintech_employer() -> None:
    case = _cases()["GC-042"]
    pred = FixedP1System().predict(case)
    assert all(m.job_id != "880027" for m in pred.matches)


def test_fixed_returns_empty_for_on_call_no_match() -> None:
    case = _cases()["GC-048"]
    assert FixedP1System().predict(case).matches == []
    assert P1RulesSystem().predict(case).matches != []


def test_fixed_has_zero_violations_on_the_full_golden_set() -> None:
    system = FixedP1System()
    for case in _cases().values():
        m = evaluate_case(case, system.predict(case))
        assert m.dealbreaker_violations == 0, case.case_id


def test_cheap_system_is_worse_than_current() -> None:
    cases = _cases()
    current = P1RulesSystem()
    cheap = CheapLexicalSystem()
    cur_viol = sum(
        evaluate_case(c, current.predict(c)).dealbreaker_violations
        for c in cases.values())
    cheap_viol = sum(
        evaluate_case(c, cheap.predict(c)).dealbreaker_violations
        for c in cases.values())
    assert cheap_viol > cur_viol
