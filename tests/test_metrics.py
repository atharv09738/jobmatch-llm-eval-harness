"""Unit tests for retrieval and dealbreaker metrics."""
from __future__ import annotations

import pytest

from evalkit.metrics import (
    dealbreaker_metrics,
    evaluate_case,
    hit_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from evalkit.schemas import CasePrediction, GoldenCase, Match, Preferences


def test_precision_mrr_and_hit() -> None:
    ranked = ["a", "x", "b", "y", "c"]
    relevant = {"a", "b", "c"}
    assert precision_at_k(ranked, relevant, 5) == pytest.approx(3 / 5)
    assert recall_at_k(ranked, relevant, 5) == pytest.approx(1.0)
    assert reciprocal_rank(ranked, relevant) == pytest.approx(1.0)
    assert hit_at_k(ranked, relevant, 5) == 1.0
    assert reciprocal_rank(["x", "y", "a"], relevant) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x", "y"], relevant) == 0.0


def test_ndcg_rewards_early_hits() -> None:
    relevant = {"a", "b"}
    early = ndcg_at_k(["a", "b", "x"], relevant, 3)
    late = ndcg_at_k(["x", "a", "b"], relevant, 3)
    assert early == pytest.approx(1.0)
    assert 0 < late < early


def test_dealbreaker_metrics() -> None:
    good = Match(job_id="1", fit_score=0.1, warnings=["DEALBREAKER: finance"])
    bad = Match(job_id="2", fit_score=0.8, warnings=[])
    m = dealbreaker_metrics([good, bad], {"1", "2"})
    assert m["forbidden_present"] == 2
    assert m["violations"] == 1
    assert m["compliance"] == pytest.approx(0.5)
    assert m["warning_coverage"] == pytest.approx(0.5)
    assert m["max_forbidden_score"] == pytest.approx(0.8)


def test_no_match_case_inverts_scoring() -> None:
    case = GoldenCase(
        case_id="N1", name="n", user_query="q",
        preferences=Preferences(role="data engineer"),
        relevant_job_ids=[], forbidden_job_ids=["1"],
        no_match_expected=True)
    empty = CasePrediction(case_id="N1", matches=[])
    padded = CasePrediction(case_id="N1", matches=[Match(job_id="2", fit_score=0.9)])
    assert evaluate_case(case, empty).p5 == 1.0
    assert evaluate_case(case, padded).p5 == 0.0
    assert evaluate_case(case, padded).compliance == 0.0


def test_evaluate_case_compliance() -> None:
    case = GoldenCase(
        case_id="C1", name="c", user_query="q",
        preferences=Preferences(role="data scientist"),
        relevant_job_ids=["1"], forbidden_job_ids=["2"])
    pred = CasePrediction(case_id="C1", matches=[
        Match(job_id="1", fit_score=0.9),
        Match(job_id="2", fit_score=0.9, warnings=[]),
    ])
    m = evaluate_case(case, pred)
    assert m.p5 == pytest.approx(0.2)
    assert m.compliance == 0.0
    assert m.max_forbidden_score == pytest.approx(0.9)
