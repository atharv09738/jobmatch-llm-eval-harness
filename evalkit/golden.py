"""Golden-set loading and structural validation.

The golden set is the contract the rest of the harness trusts. Any mistake here
silently poisons every metric, so loading is strict: unknown ids, duplicate
case ids, overlapping labels and malformed cases all raise immediately.
"""
from __future__ import annotations

import ast
import csv
import json
from collections import Counter
from pathlib import Path

from .schemas import GoldenCase, Job

MIN_CASES = 40
MAX_CASES = 60
MIN_DEALBREAKER_CASES = 5


# ---------------------------------------------------------------- job corpus

def _parse_skills(raw: str | None) -> list[str]:
    if not raw:
        return []
    s = str(raw).strip()
    if s.startswith("[") and s.endswith("]"):
        try:
            v = ast.literal_eval(s)
            if isinstance(v, list):
                return [str(x).strip() for x in v if str(x).strip()]
        except (ValueError, SyntaxError):
            pass
    out: list[str] = []
    for token in s.replace(";", ",").split(","):
        token = token.strip()
        if token and token.lower() not in {"nan", "none"}:
            out.append(token)
    return out


def load_jobs(path: str | Path) -> dict[str, Job]:
    """Load the shared 60-posting CSV into job_id -> Job."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"postings not found: {path}")
    jobs: dict[str, Job] = {}
    with path.open(newline="", encoding="utf-8") as fh:
        for i, row in enumerate(csv.DictReader(fh)):
            job_id = str(row.get("job_id") or row.get("id") or i).strip()
            jobs[job_id] = Job(
                job_id=job_id,
                title=(row.get("title") or row.get("job_title") or "").strip(),
                company=(row.get("company_name") or row.get("company") or "").strip(),
                location=(row.get("location") or "").strip(),
                description=(row.get("description") or "").strip(),
                skills=_parse_skills(row.get("skills_desc") or row.get("skills")),
                work_type=(row.get("formatted_work_type") or row.get("work_type") or "").strip(),
                experience_level=(row.get("formatted_experience_level")
                                  or row.get("experience_level") or "").strip(),
            )
    if not jobs:
        raise ValueError(f"no usable rows in {path}")
    return jobs


# ---------------------------------------------------------------- golden set

def load_golden(path: str | Path, jobs: dict[str, Job] | None = None) -> list[GoldenCase]:
    """Load and validate the golden set. Raises ValueError on any defect."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"golden set not found: {path}")
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "cases" in raw:
        raw = raw["cases"]
    if not isinstance(raw, list):
        raise ValueError("golden set must be a JSON list or {'cases': [...]}")

    cases = [GoldenCase.model_validate(item) for item in raw]

    if not (MIN_CASES <= len(cases) <= MAX_CASES):
        raise ValueError(
            f"golden set must contain {MIN_CASES}-{MAX_CASES} cases, got {len(cases)}")

    ids = [c.case_id for c in cases]
    dupes = [k for k, n in Counter(ids).items() if n > 1]
    if dupes:
        raise ValueError(f"duplicate case ids: {dupes}")

    if jobs is not None:
        known = set(jobs)
        for case in cases:
            unknown = (set(case.relevant_job_ids) | case.forbidden) - known
            if unknown:
                raise ValueError(f"{case.case_id}: unknown job ids {sorted(unknown)}")
            overlap = case.relevant & case.forbidden
            if overlap:
                raise ValueError(
                    f"{case.case_id}: ids labelled both relevant and forbidden: {sorted(overlap)}")
            if case.no_match_expected and case.relevant_job_ids:
                raise ValueError(
                    f"{case.case_id}: no_match_expected but relevant ids are listed")
            if case.no_match_expected and not case.forbidden_job_ids:
                raise ValueError(
                    f"{case.case_id}: no_match_expected needs at least one forbidden id "
                    "so the harness can verify the refusal")

    with_forbidden = [c for c in cases if c.forbidden_job_ids]
    if len(with_forbidden) < MIN_DEALBREAKER_CASES:
        raise ValueError(
            f"golden set needs at least {MIN_DEALBREAKER_CASES} cases with explicit "
            f"dealbreaker violations, got {len(with_forbidden)}")

    return cases


def summarise(cases: list[GoldenCase]) -> dict[str, object]:
    """Small provenance block used by the scorecard and README."""
    roles = Counter(c.preferences.role for c in cases if c.preferences.role)
    levels = Counter(c.preferences.seniority for c in cases if c.preferences.seniority)
    return {
        "cases": len(cases),
        "dealbreaker_cases": sum(1 for c in cases if c.forbidden_job_ids),
        "no_match_cases": sum(1 for c in cases if c.no_match_expected),
        "roles": dict(roles),
        "levels": dict(levels),
        "locations": sorted({loc for c in cases for loc in c.preferences.locations}),
        "skills": sorted({s for c in cases for s in c.preferences.must_have_skills}),
    }
