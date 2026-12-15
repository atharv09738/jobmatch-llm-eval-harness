"""Scorecard and report rendering tests."""
from __future__ import annotations

from pathlib import Path

from evalkit.report import render_html, render_markdown, write_scorecard
from evalkit.scorecard import build_scorecard
from evalkit.schemas import CaseMetrics, EvalResult


def _result(system: str, p5: float, compliance: float,
            with_case: bool = False) -> EvalResult:
    cases = []
    if with_case:
        cases = [CaseMetrics(
            case_id="GC-042", p5=0.0, recall5=0.0, mrr=0.0, hit5=0.0,
            dealbreaker_violations=1 if compliance < 1 else 0,
            forbidden_present=1 if compliance < 1 else 0,
            compliance=compliance, warning_coverage=compliance,
            max_forbidden_score=0.9 if compliance < 1 else 0.0,
            latency_ms=1.0)]
    return EvalResult(
        system=system, model="test", judge="offline", cases=cases,
        aggregate={
            "cases": 48.0, "p5": p5, "recall5": 0.8, "mrr": 0.9, "hit5": 0.95,
            "compliance": compliance, "warning_coverage": compliance,
            "violations": 24.0, "forbidden_present": 24.0,
            "rubric_faithfulness": 4.0, "rubric_dealbreaker": 4.0,
            "rubric_reason": 4.0, "rubric_overall": 4.0,
            "judged_cases": 48.0, "latency_p50_ms": 1.0,
            "latency_p95_ms": 2.0,
        })


def test_scorecard_rows_and_delta() -> None:
    card = build_scorecard(_result("current", 0.50, 0.75),
                           _result("cheap", 0.40, 0.60))
    metrics = {r.metric for r in card.rows}
    assert {"P@5", "MRR", "Dealbreaker compliance", "Rubric: overall"} <= metrics
    p5 = next(r for r in card.rows if r.metric == "P@5")
    assert p5.delta > 0
    assert p5.higher_is_better


def test_fix_table_isolates_failure_cases() -> None:
    card = build_scorecard(_result("current", 0.50, 0.0, with_case=True),
                           _result("cheap", 0.40, 0.60),
                           fixed=_result("fixed", 0.55, 1.0, with_case=True))
    assert card.fix_rows
    compliance = next(r for r in card.fix_rows
                     if r.metric == "Dealbreaker compliance")
    assert compliance.delta > 0


def test_markdown_and_html_render(tmp_path: Path) -> None:
    card = build_scorecard(_result("current", 0.50, 0.75),
                           _result("cheap", 0.40, 0.60))
    md = render_markdown(card)
    html = render_html(card, {"golden_summary": {"cases": 48,
                                                "dealbreaker_cases": 20,
                                                "no_match_cases": 1},
                              "judge": "zai"})
    assert "Scorecard" in md and "Dealbreaker compliance" in md
    assert "<table>" in html and "Dealbreaker compliance" in html
    md_path, html_path = write_scorecard(card, tmp_path)
    assert md_path.exists() and html_path.exists()
