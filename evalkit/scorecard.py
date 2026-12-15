"""Scorecard: one table, current system vs the cheaper system.

The scorecard is deliberately model-agnostic: it compares two EvalResults.
By default those are `agent-current` and `agent-cheap`, but any two exported
prediction sets can be compared (e.g. gpt-4o vs gpt-4o-mini) by passing them as
`--current` and `--cheap`.

A second small table isolates the failure-fix story on the dealbreaker cases,
so the before/after is not diluted by the 30+ cases where both systems agree.
"""
from __future__ import annotations

from datetime import datetime, timezone

from .metrics import aggregate
from .schemas import EvalResult, Scorecard, ScorecardRow


def _row(metric: str, current: float, cheap: float,
         higher_is_better: bool = True) -> ScorecardRow:
    return ScorecardRow(
        metric=metric, current=round(current, 4), cheap=round(cheap, 4),
        delta=round(current - cheap, 4), higher_is_better=higher_is_better)


def _row_fix(metric: str, current: float, fixed: float,
             higher_is_better: bool = True) -> ScorecardRow:
    """Before/after delta where positive always means 'the fix improved it'."""
    improvement = (fixed - current) if higher_is_better else (current - fixed)
    return ScorecardRow(
        metric=metric, current=round(current, 4), cheap=round(fixed, 4),
        delta=round(improvement, 4), higher_is_better=higher_is_better)


def build_scorecard(current: EvalResult, cheap: EvalResult,
                    fixed: EvalResult | None = None) -> Scorecard:
    a, b = current.aggregate, cheap.aggregate
    rows = [
        _row("Cases evaluated", a["cases"], b["cases"]),
        _row("P@5", a["p5"], b["p5"]),
        _row("Recall@5", a["recall5"], b["recall5"]),
        _row("MRR", a["mrr"], b["mrr"]),
        _row("Hit@5", a["hit5"], b["hit5"]),
        _row("Dealbreaker compliance", a["compliance"], b["compliance"]),
        _row("Dealbreaker warning coverage", a["warning_coverage"], b["warning_coverage"]),
        _row("Dealbreaker violations (count)", a["violations"], b["violations"],
             higher_is_better=False),
        _row("Rubric: faithfulness", a["rubric_faithfulness"], b["rubric_faithfulness"]),
        _row("Rubric: dealbreaker compliance", a["rubric_dealbreaker"], b["rubric_dealbreaker"]),
        _row("Rubric: reason quality", a["rubric_reason"], b["rubric_reason"]),
        _row("Rubric: overall", a["rubric_overall"], b["rubric_overall"]),
        _row("p50 latency (ms)", a["latency_p50_ms"], b["latency_p50_ms"],
             higher_is_better=False),
        _row("p95 latency (ms)", a["latency_p95_ms"], b["latency_p95_ms"],
             higher_is_better=False),
    ]

    fix_rows: list[ScorecardRow] = []
    if fixed is not None:
        # Compare on the SAME case ids: the cases where the current system can
        # fail (forbidden job shown, or an expected no-match that was padded).
        deal_ids = {c.case_id for c in current.cases
                    if c.forbidden_present or c.p5 == 0}

        def subset(result: EvalResult) -> list:
            return [c for c in result.cases if c.case_id in deal_ids]

        cur = aggregate(subset(current))
        fix = aggregate(subset(fixed))
        fix_rows = [
            _row_fix("Dealbreaker cases", cur["cases"], fix["cases"]),
            _row_fix("Dealbreaker compliance", cur["compliance"], fix["compliance"]),
            _row_fix("Dealbreaker warning coverage", cur["warning_coverage"], fix["warning_coverage"]),
            _row_fix("Dealbreaker violations (count)", cur["violations"], fix["violations"],
                     higher_is_better=False),
            _row_fix("P@5 on those cases", cur["p5"], fix["p5"]),
        ]

    notes = [
        "P@5, MRR and Hit@5 are computed against hand-labelled relevant ids; "
        "they are retrieval metrics, not judge opinions.",
        "Compliance counts a forbidden job as a violation only when it appears "
        "without a dealbreaker warning and with fit_score > 0.2.",
        "Rubric scores are 1-5 means over the judged cases; see rubric.py for "
        "the written anchors.",
    ]
    return Scorecard(
        generated_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        current_label=current.system, cheap_label=cheap.system,
        rows=rows, fix_rows=fix_rows, notes=notes)
