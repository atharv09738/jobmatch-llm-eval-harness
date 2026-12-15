"""Evaluate one prediction file against the golden set."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

from .config import settings
from .golden import load_golden, load_jobs, summarise
from .judges import Judge, build_judge
from .metrics import aggregate, evaluate_case
from .schemas import CaseMetrics, CasePrediction, EvalResult, GoldenCase, PredictionFile


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def load_prediction_file(path: str | Path) -> PredictionFile:
    import json
    return PredictionFile.model_validate(
        json.loads(Path(path).read_text(encoding="utf-8")))


def evaluate_predictions(cases: list[GoldenCase], prediction_file: PredictionFile,
                         judge: Judge, jobs: dict,
                         label: str | None = None) -> EvalResult:
    case_metrics: list[CaseMetrics] = []
    for case in cases:
        pred = prediction_file.cases.get(case.case_id) or CasePrediction(
            case_id=case.case_id, query=case.user_query, matches=[],
            error="missing prediction")
        judgement = judge.judge(case, pred, jobs)
        case_metrics.append(evaluate_case(case, pred, judgement))

    agg = aggregate(case_metrics)
    agg["judge_fallbacks"] = float(getattr(judge, "fallbacks", 0))
    agg["judge_calls"] = float(getattr(judge, "calls", 0))
    return EvalResult(
        system=label or prediction_file.system,
        model=prediction_file.model,
        judge=getattr(judge, "name", "offline"),
        generated_at=_now(),
        cases=case_metrics,
        aggregate=agg)


def run(cases: list[GoldenCase], prediction_path: str | Path,
        judge_name: str | None = None, label: str | None = None) -> EvalResult:
    judge = build_judge(judge_name)
    prediction_file = load_prediction_file(prediction_path)
    jobs = load_jobs(settings.postings_path)
    return evaluate_predictions(cases, prediction_file, judge, jobs, label)


def context() -> tuple[list[GoldenCase], dict, dict]:
    """Load the golden set, job corpus and a provenance summary."""
    cases = load_golden(settings.golden_path)
    jobs = load_jobs(settings.postings_path)
    return cases, jobs, summarise(cases)
