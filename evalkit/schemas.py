"""Typed data contracts for the harness.

Three groups:
  * golden set   - GoldenCase + Preferences (what the user asked for)
  * system I/O   - Match / CasePrediction / PredictionFile (what a system returned)
  * evaluation   - Judgement / CaseMetrics / EvalResult (what the harness decided)

The prediction contract deliberately mirrors Project 1's MatchReport
(job_id, title, company, location, fit_score, reasons, warnings, skills), so
the real agent's JSON can be dropped in without transformation.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Score = int  # 1..5, rubric score


# ---------------------------------------------------------------- preferences

class Preferences(BaseModel):
    """The same preference shape Project 1 stores per user."""
    model_config = ConfigDict(extra="forbid")

    role: str | None = None
    must_have_skills: list[str] = Field(default_factory=list)
    nice_to_have_skills: list[str] = Field(default_factory=list)
    dealbreakers: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    seniority: Literal["junior", "mid", "senior", "lead"] | None = None
    work_type: Literal["full-time", "part-time", "contract", "internship"] | None = None
    min_salary: int | None = None


# ---------------------------------------------------------------- golden case

class GoldenCase(BaseModel):
    """One labelled evaluation case.

    `relevant_job_ids` are the known-correct matches for the query.
    `forbidden_job_ids` are jobs that violate an explicit dealbreaker (or a
    hard constraint) and must never be recommended without a warning and a
    capped score. `no_match_expected` marks cases where the honest answer is
    "nothing fits" (e.g. a dealbreaker every posting trips).
    """
    model_config = ConfigDict(extra="forbid")

    case_id: str
    name: str
    user_query: str
    preferences: Preferences
    relevant_job_ids: list[str] = Field(default_factory=list)
    forbidden_job_ids: list[str] = Field(default_factory=list)
    dealbreaker_terms: list[str] = Field(default_factory=list)
    no_match_expected: bool = False
    notes: str = ""

    @field_validator("relevant_job_ids", "forbidden_job_ids", "dealbreaker_terms")
    @classmethod
    def _no_empty(cls, v: list[str]) -> list[str]:
        return [x.strip() for x in v if x and x.strip()]

    @property
    def relevant(self) -> set[str]:
        return set(self.relevant_job_ids)

    @property
    def forbidden(self) -> set[str]:
        return set(self.forbidden_job_ids)


# ---------------------------------------------------------------- job corpus

class Job(BaseModel):
    """One posting from the shared 60-posting dataset (Project 1 & 2)."""
    model_config = ConfigDict(extra="ignore")

    job_id: str
    title: str = ""
    company: str = ""
    location: str = ""
    description: str = ""
    skills: list[str] = Field(default_factory=list)
    work_type: str = ""
    experience_level: str = ""

    @property
    def text(self) -> str:
        return " ".join([self.title, self.company, self.location,
                         " ".join(self.skills), self.description]).lower()


# ---------------------------------------------------------------- predictions

class Match(BaseModel):
    """A ranked match, identical in shape to Project 1's MatchReport."""
    model_config = ConfigDict(extra="ignore")

    job_id: str
    title: str = ""
    company: str = ""
    location: str = ""
    fit_score: float = Field(default=0.0, ge=0.0, le=1.0)
    reasons: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    skills: list[str] = Field(default_factory=list)

    @field_validator("reasons", "warnings", "skills")
    @classmethod
    def _clean(cls, v: list[str]) -> list[str]:
        return [s.strip() for s in v if s and s.strip()]

    @property
    def has_dealbreaker_warning(self) -> bool:
        return any("dealbreaker" in w.lower() for w in self.warnings)


class CasePrediction(BaseModel):
    model_config = ConfigDict(extra="ignore")

    case_id: str
    query: str = ""
    matches: list[Match] = Field(default_factory=list)
    latency_ms: float = 0.0
    system: str = ""
    error: str | None = None

    @property
    def ranked_ids(self) -> list[str]:
        return [m.job_id for m in self.matches]


class PredictionFile(BaseModel):
    model_config = ConfigDict(extra="ignore")

    system: str
    model: str = "rules"
    generated_at: str = ""
    cases: dict[str, CasePrediction] = Field(default_factory=dict)


# ---------------------------------------------------------------- evaluation

class Judgement(BaseModel):
    """LLM-as-judge output for one case, each dimension scored 1..5."""
    model_config = ConfigDict(extra="ignore")

    case_id: str
    judge: str = "offline"
    faithfulness: Score = Field(ge=1, le=5)
    dealbreaker_compliance: Score = Field(ge=1, le=5)
    reason_quality: Score = Field(ge=1, le=5)
    overall: Score = Field(ge=1, le=5)
    failure_modes: list[str] = Field(default_factory=list)
    rationale: str = ""


class CaseMetrics(BaseModel):
    model_config = ConfigDict(extra="ignore")

    case_id: str
    p5: float
    recall5: float = 0.0
    mrr: float
    hit5: float
    dealbreaker_violations: int
    forbidden_present: int
    compliance: float
    warning_coverage: float
    max_forbidden_score: float
    latency_ms: float
    judgement: Judgement | None = None


class EvalResult(BaseModel):
    model_config = ConfigDict(extra="ignore")

    system: str
    model: str = "rules"
    judge: str = "offline"
    generated_at: str = ""
    cases: list[CaseMetrics] = Field(default_factory=list)
    aggregate: dict[str, float] = Field(default_factory=dict)


class ScorecardRow(BaseModel):
    metric: str
    current: float | int | str
    cheap: float | int | str
    delta: float | str
    higher_is_better: bool = True


class Scorecard(BaseModel):
    generated_at: str = ""
    current_label: str = "agent-current"
    cheap_label: str = "agent-cheap"
    rows: list[ScorecardRow] = Field(default_factory=list)
    fix_rows: list[ScorecardRow] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)
