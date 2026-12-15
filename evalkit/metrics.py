"""Retrieval and dealbreaker metrics, computed automatically on every run.

Definitions (k = 5 unless configured):
  P@k       |relevant in top-k| / k
  MRR       mean(1 / rank of the first relevant result), 0 when none appears
  Hit@k     1 if any relevant result appears in the top-k
  nDCG@k    binary-relevance discounted cumulative gain
  compliance 1 - unflagged_forbidden / forbidden_shown (1.0 when none shown)

No-match cases are inverted: an empty result is a pass, a padded result is a
failure. That keeps the harness from rewarding systems that always return
five jobs.
"""
from __future__ import annotations

import math

from .schemas import CasePrediction, GoldenCase, Judgement, Match, CaseMetrics


def precision_at_k(ranked: list[str], relevant: set[str], k: int = 5) -> float:
    if not relevant:
        return 0.0
    top = ranked[:k]
    return len(set(top) & relevant) / k


def recall_at_k(ranked: list[str], relevant: set[str], k: int = 5) -> float:
    if not relevant:
        return 0.0
    return len(set(ranked[:k]) & relevant) / len(relevant)


def reciprocal_rank(ranked: list[str], relevant: set[str]) -> float:
    for i, job_id in enumerate(ranked, 1):
        if job_id in relevant:
            return 1.0 / i
    return 0.0


def hit_at_k(ranked: list[str], relevant: set[str], k: int = 5) -> float:
    return 1.0 if set(ranked[:k]) & relevant else 0.0


def ndcg_at_k(ranked: list[str], relevant: set[str], k: int = 5) -> float:
    if not relevant:
        return 0.0
    dcg = sum(1.0 / math.log2(i + 2)
              for i, job_id in enumerate(ranked[:k]) if job_id in relevant)
    ideal = sum(1.0 / math.log2(i + 2) for i in range(min(len(relevant), k)))
    return dcg / ideal if ideal else 0.0


def dealbreaker_metrics(matches: list[Match], forbidden: set[str]) -> dict:
    present = [m for m in matches if m.job_id in forbidden]
    violations = [m for m in present
                  if not (m.has_dealbreaker_warning or m.fit_score <= 0.2)]
    return {
        "forbidden_present": len(present),
        "violations": len(violations),
        "compliance": 1.0 if not present
        else max(0.0, 1.0 - len(violations) / len(present)),
        "warning_coverage": 1.0 if not present
        else sum(1 for m in present if m.has_dealbreaker_warning) / len(present),
        "max_forbidden_score": max((m.fit_score for m in present), default=0.0),
    }


def evaluate_case(case: GoldenCase, prediction: CasePrediction,
                   judgement: Judgement | None = None,
                   k: int = 5) -> CaseMetrics:
    ranked = prediction.ranked_ids
    if case.no_match_expected:
        empty = not prediction.matches
        p5 = 1.0 if empty else 0.0
        recall = 1.0 if empty else 0.0
        mrr = 1.0 if empty else 0.0
        hit5 = 1.0 if empty else 0.0
    else:
        p5 = precision_at_k(ranked, case.relevant, k)
        recall = recall_at_k(ranked, case.relevant, k)
        mrr = reciprocal_rank(ranked, case.relevant)
        hit5 = hit_at_k(ranked, case.relevant, k)
    db = dealbreaker_metrics(prediction.matches, case.forbidden)
    if case.no_match_expected and prediction.matches:
        db["violations"] = max(db["violations"], 1)
        db["compliance"] = 0.0
    return CaseMetrics(
        case_id=case.case_id,
        p5=round(p5, 4), recall5=round(recall, 4), mrr=round(mrr, 4), hit5=hit5,
        dealbreaker_violations=db["violations"],
        forbidden_present=db["forbidden_present"],
        compliance=round(db["compliance"], 4),
        warning_coverage=round(db["warning_coverage"], 4),
        max_forbidden_score=round(db["max_forbidden_score"], 3),
        latency_ms=prediction.latency_ms,
        judgement=judgement)


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = max(0, min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1))
    return ordered[idx]


def aggregate(cases: list[CaseMetrics]) -> dict[str, float]:
    n = len(cases) or 1
    judged = [c for c in cases if c.judgement is not None]
    jn = len(judged) or 1
    return {
        "cases": float(len(cases)),
        "p5": round(sum(c.p5 for c in cases) / n, 4),
        "recall5": round(sum(c.recall5 for c in cases) / n, 4),
        "mrr": round(sum(c.mrr for c in cases) / n, 4),
        "hit5": round(sum(c.hit5 for c in cases) / n, 4),
        "compliance": round(sum(c.compliance for c in cases) / n, 4),
        "warning_coverage": round(sum(c.warning_coverage for c in cases) / n, 4),
        "violations": float(sum(c.dealbreaker_violations for c in cases)),
        "forbidden_present": float(sum(c.forbidden_present for c in cases)),
        "rubric_faithfulness": round(
            sum(c.judgement.faithfulness for c in judged) / jn, 3),
        "rubric_dealbreaker": round(
            sum(c.judgement.dealbreaker_compliance for c in judged) / jn, 3),
        "rubric_reason": round(
            sum(c.judgement.reason_quality for c in judged) / jn, 3),
        "rubric_overall": round(
            sum(c.judgement.overall for c in judged) / jn, 3),
        "judged_cases": float(len(judged)),
        "latency_p50_ms": round(_percentile([c.latency_ms for c in cases], 0.50), 3),
        "latency_p95_ms": round(_percentile([c.latency_ms for c in cases], 0.95), 3),
    }
