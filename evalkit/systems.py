"""Systems under evaluation.

A "system" is anything that turns a GoldenCase into a ranked list of Match
objects. Three are bundled so the harness runs end-to-end with no external
services:

  P1RulesSystem      - faithful port of Project 1's shipped scorer
                       (label: agent-current)
  FixedP1System       - same scorer + strict dealbreaker handling
                       (label: agent-fixed, the "after" of the failure story)
  CheapLexicalSystem  - a cheap lexical-only scorer with no dealbreaker logic
                       (label: agent-cheap, the cheaper model in the scorecard)
  JsonSystem          - replays a prediction file exported by the real agent
                       (Project 1's API or its demo transcript)

Replacing `CheapLexicalSystem` with a real cheaper model is one flag:
export its predictions with the same JSON contract and pass `--cheap`.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol

from . import p1_scoring
from .fixed_scoring import rank_fixed
from .schemas import CasePrediction, GoldenCase, Job, Match, PredictionFile
from .golden import load_jobs


class System(Protocol):
    name: str
    model: str

    def predict(self, case: GoldenCase) -> CasePrediction: ...


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ------------------------------------------------------------------ current

class P1RulesSystem:
    """The agent as it ships today: keyword candidates + Project 1 scoring."""

    name = "agent-current"
    model = "p1-rules"

    def __init__(self, postings_path: str | Path | None = None):
        from .config import settings
        path = postings_path or settings.postings_path
        self.jobs: list[Job] = list(load_jobs(path).values())

    def predict(self, case: GoldenCase) -> CasePrediction:
        t0 = time.perf_counter()
        cands = p1_scoring.keyword_candidates(self.jobs, case.user_query, k=15)
        matches = p1_scoring.rank(case.preferences, cands, limit=5)
        return CasePrediction(
            case_id=case.case_id, query=case.user_query, matches=matches,
            latency_ms=round((time.perf_counter() - t0) * 1000, 3),
            system=self.name)


# ------------------------------------------------------------------ fixed

class FixedP1System(P1RulesSystem):
    """Project 1 scoring + morphology-aware dealbreakers that drop hard hits."""

    name = "agent-fixed"
    model = "p1-rules+strict-dealbreakers"

    def predict(self, case: GoldenCase) -> CasePrediction:
        t0 = time.perf_counter()
        cands = p1_scoring.keyword_candidates(self.jobs, case.user_query, k=15)
        matches = rank_fixed(case.preferences, cands, limit=5)
        return CasePrediction(
            case_id=case.case_id, query=case.user_query, matches=matches,
            latency_ms=round((time.perf_counter() - t0) * 1000, 3),
            system=self.name)


# ------------------------------------------------------------------ cheap

class CheapLexicalSystem:
    """Cheap baseline: lexical overlap only, no dealbreakers, boilerplate reasons."""

    name = "agent-cheap"
    model = "lexical-lite"

    def __init__(self, postings_path: str | Path | None = None):
        from .config import settings
        path = postings_path or settings.postings_path
        self.jobs: list[Job] = list(load_jobs(path).values())

    def _score(self, case: GoldenCase, job: Job) -> float:
        prefs = case.preferences
        q = p1_scoring._tokenize(" ".join(
            [prefs.role or ""] + prefs.must_have_skills[:3] + prefs.locations[:2]))
        if not q:
            q = p1_scoring._tokenize(case.user_query)
        title = set(p1_scoring._tokenize(job.title))
        skills = set(p1_scoring._tokenize(" ".join(job.skills)))
        loc = set(p1_scoring._tokenize(job.location))
        return (0.5 * p1_scoring._overlap(q, title)
                + 0.3 * p1_scoring._overlap(q, skills)
                + 0.2 * p1_scoring._overlap(q, loc))

    def predict(self, case: GoldenCase) -> CasePrediction:
        t0 = time.perf_counter()
        cands = p1_scoring.keyword_candidates(self.jobs, case.user_query, k=15)
        scored: list[tuple[float, Job]] = [(self._score(case, j), j) for j in cands]
        scored.sort(key=lambda x: -x[0])
        matches = [
            Match(job_id=j.job_id, title=j.title, company=j.company,
                  location=j.location, fit_score=round(min(1.0, s), 3),
                  reasons=[f"keyword match for '{case.preferences.role or 'jobs'}'"],
                  warnings=[], skills=j.skills[:8])
            for s, j in scored[:5]
        ]
        return CasePrediction(
            case_id=case.case_id, query=case.user_query, matches=matches,
            latency_ms=round((time.perf_counter() - t0) * 1000, 3),
            system=self.name)


# ------------------------------------------------------------------ replay

class JsonSystem:
    """Replays an exported prediction file (the real agent, or any model)."""

    def __init__(self, path: str | Path, label: str | None = None):
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        self.file = PredictionFile.model_validate(raw)
        self.name = label or self.file.system
        self.model = self.file.model

    def predict(self, case: GoldenCase) -> CasePrediction:
        pred = self.file.cases.get(case.case_id)
        if pred is None:
            return CasePrediction(
                case_id=case.case_id, query=case.user_query, matches=[],
                system=self.name,
                error=f"missing prediction for {case.case_id}")
        return pred.model_copy(update={"system": self.name})


# ------------------------------------------------------------------ factory

def build_system(name: str, **kwargs) -> System:
    name = name.lower()
    if name in {"current", "agent-current", "p1"}:
        return P1RulesSystem(**kwargs)
    if name in {"fixed", "agent-fixed"}:
        return FixedP1System(**kwargs)
    if name in {"cheap", "agent-cheap", "lexical"}:
        return CheapLexicalSystem(**kwargs)
    if name in {"json", "replay"}:
        return JsonSystem(**kwargs)
    raise ValueError(f"unknown system '{name}'")


def generate_predictions(system: System, cases: list[GoldenCase],
                         out_path: str | Path) -> PredictionFile:
    out: dict[str, CasePrediction] = {}
    for case in cases:
        out[case.case_id] = system.predict(case)
    payload = PredictionFile(
        system=system.name, model=system.model,
        generated_at=_now(), cases=out)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(payload.model_dump_json(indent=2), encoding="utf-8")
    return payload
