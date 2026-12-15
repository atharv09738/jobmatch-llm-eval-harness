"""Faithful port of Project 1's deterministic scorer.

Source: `jobagent/scoring.py` in the Project 1 repo
(atharv09738/Semantic-Job-Search-and-Matching, job-agent/). The only changes
are the import of the harness's Pydantic `Job` / `Preferences` / `Match`
models; every weight, token rule and cap is kept identical so the "current"
system in the harness behaves like the agent that ships today.

score = 0.35*must_have_coverage + 0.15*nice_coverage + 0.25*role_match
        + 0.15*seniority_match + 0.10*location_match
Dealbreakers cap the raw score at 0.15 and add an explicit warning.
"""
from __future__ import annotations

import re

from .schemas import Job, Match, Preferences

STOP = {"in", "at", "of", "and", "the", "a", "with", "for", "to"}

WEIGHTS = {
    "must_have_skills": 0.35,
    "nice_skills": 0.15,
    "title_match": 0.25,
    "seniority": 0.15,
    "location": 0.10,
}


def _tok(s: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9+#.]+", str(s).lower()) if len(t) > 1} - STOP


def _skill_terms(skills: list[str]) -> set[str]:
    out: set[str] = set()
    for sk in skills:
        out |= _tok(sk)
    return out


def score_job(prefs: Preferences, job: Job) -> Match:
    """Deterministic fit scoring: preferences x posting -> Match."""
    w = WEIGHTS
    reasons: list[str] = []
    warnings: list[str] = []

    job_skills = _skill_terms(job.skills) or _tok(" ".join(job.skills))
    doc_text = _tok(job.title + " " + job.description[:2000])

    # ---- must-have skills
    have, missing = [], []
    if prefs.must_have_skills:
        for s in prefs.must_have_skills:
            st = _tok(s)
            if st and st <= (job_skills | doc_text):
                have.append(s)
            else:
                missing.append(s)
        cov = len(have) / len(prefs.must_have_skills)
    else:
        cov = 1.0
    s_skills = w["must_have_skills"] * cov

    # ---- nice to have
    if prefs.nice_to_have_skills:
        n_hit = sum(1 for s in prefs.nice_to_have_skills
                    if _tok(s) and _tok(s) <= (job_skills | doc_text))
        nice_cov = n_hit / len(prefs.nice_to_have_skills)
        s_nice = w["nice_skills"] * nice_cov
        if n_hit:
            got = [s for s in prefs.nice_to_have_skills
                   if _tok(s) and _tok(s) <= (job_skills | doc_text)]
            reasons.append(f"nice-to-haves present: {', '.join(got[:3])}")
    else:
        s_nice = w["nice_skills"] * 1.0 if prefs.must_have_skills else 0.0

    # ---- role / title
    if prefs.role:
        rt = _tok(prefs.role)
        tt = _tok(job.title)
        inter = rt & tt
        title_cov = len(inter) / len(rt) if rt else 0.0
        if title_cov < 1.0:
            in_desc = rt & doc_text
            title_cov = max(title_cov, 0.5 * len(in_desc) / len(rt) if rt else 0.0)
        s_title = w["title_match"] * title_cov
        if title_cov >= 0.6:
            reasons.append(f"role matches '{prefs.role}'")
        elif title_cov >= 0.3:
            warnings.append(f"partial role match for '{prefs.role}'")
    else:
        s_title = w["title_match"] * 0.5

    # ---- seniority
    level_words = {
        "junior": {"junior", "entry", "graduate", "i", "associate"},
        "mid": {"mid", "ii", "intermediate"},
        "senior": {"senior", "iii", "sr"},
        "lead": {"lead", "principal", "staff", "iv", "head", "chief"},
    }
    if prefs.seniority:
        want = prefs.seniority
        jt = _tok(job.title)
        lvl_found = None
        for lvl, words in level_words.items():
            if jt & words:
                lvl_found = lvl
                break
        if lvl_found == want:
            s_sen = w["seniority"]
            reasons.append(f"seniority {want} matches")
        elif lvl_found is None:
            s_sen = w["seniority"] * 0.6
        else:
            order = ["junior", "mid", "senior", "lead"]
            d = abs(order.index(lvl_found) - order.index(want))
            s_sen = w["seniority"] * max(0.0, 0.5 - 0.2 * d)
            warnings.append(f"posted level looks {lvl_found}, you want {want}")
    else:
        s_sen = w["seniority"] * 0.6

    # ---- location
    if prefs.locations:
        jloc = _tok(job.location)
        hit = any(_tok(loc) and (_tok(loc) <= jloc or _tok(loc) & jloc)
                  for loc in prefs.locations)
        remote_ok = "remote" in _tok(job.location) or "remote" in _tok(job.work_type)
        if hit:
            s_loc = w["location"]
            reasons.append(f"location {job.location.split(',')[0]} matches")
        elif remote_ok:
            s_loc = w["location"] * 0.7
            warnings.append("location unknown/remote - partial credit")
        else:
            s_loc = 0.0
            warnings.append(f"outside your locations ({', '.join(prefs.locations)})")
    else:
        s_loc = w["location"] * 0.6

    raw = s_skills + s_nice + s_title + s_sen + s_loc

    # ---- dealbreakers: exact-token cap (the behaviour under evaluation)
    for db in prefs.dealbreakers or []:
        dbt = _tok(db)
        blob = _tok(job.title + " " + " ".join(job.skills) + " " + job.location)
        if dbt and dbt <= blob:
            raw = min(raw, 0.15)
            warnings.append(f"DEALBREAKER: {db}")
        elif db.startswith("no remote") and "remote" not in blob:
            raw = min(raw, 0.15)
            warnings.append(f"DEALBREAKER: {db}")
        elif db.startswith("remote work") and "remote" in blob:
            raw = min(raw, 0.15)
            warnings.append(f"DEALBREAKER: {db}")
        elif db.startswith("location:") and db[9:].strip():
            loc = _tok(db[9:])
            if loc and loc <= _tok(job.location):
                raw = min(raw, 0.15)
                warnings.append(f"DEALBREAKER: {db}")
        elif db.startswith("role:") and db[5:].strip():
            r = _tok(db[5:])
            if r and r <= _tok(job.title):
                raw = min(raw, 0.15)
                warnings.append(f"DEALBREAKER: {db}")

    if missing:
        warnings.append(f"missing must-haves: {', '.join(missing[:4])}")
    if have:
        reasons.append(f"must-have skills present: {', '.join(have[:3])}"
                       + (f" (+{len(have) - 3})" if len(have) > 3 else ""))
    if prefs.min_salary:
        m = re.search(r"\$?\s*(\d{2,3})k?\s*(?:-|to|–)?\s*(\d{2,3})?k?\s*"
                      r"(?:/year|annually)?", job.description, re.I)
        if m and m.group(1):
            posted = int(m.group(1)) * 1000
            if posted and posted < prefs.min_salary:
                warnings.append(
                    f"salary ${posted:,} below your floor ${prefs.min_salary:,}")
                raw = min(raw, 0.45)
    if not reasons and not warnings:
        reasons.append("keyword-level match (no strong signals either way)")

    fit = max(0.0, min(1.0, raw))
    return Match(job_id=job.job_id, title=job.title, company=job.company,
                 location=job.location, fit_score=round(fit, 3),
                 reasons=reasons[:4], warnings=warnings[:4], skills=job.skills[:8])


def rank(prefs: Preferences, jobs: list[Job], limit: int = 5) -> list[Match]:
    reps = [score_job(prefs, j) for j in jobs]
    reps.sort(key=lambda r: -r.fit_score)
    return reps[:limit]


# ---------------------------------------------------------------- keyword retrieval

def _tokenize(text: str) -> list[str]:
    return [t for t in str(text).lower().replace("_", " ").split()
            if len(t) > 1 and t not in {"in", "at", "of", "and", "the", "a"}]


def _overlap(q: list[str], field_tokens: set[str]) -> float:
    if not q or not field_tokens:
        return 0.0
    hits = sum(1 for t in q if t in field_tokens)
    return hits / len(q)


def keyword_candidates(jobs: list[Job], query: str, k: int = 15) -> list[Job]:
    """Port of Project 1's KeywordBackend.search (the agent's candidate pool)."""
    q = _tokenize(query)
    if not q:
        return []
    scored = []
    for j in jobs:
        title_t = set(_tokenize(j.title))
        skill_t = set(_tokenize(" ".join(j.skills)))
        loc_t = set(_tokenize(j.location))
        comp_t = set(_tokenize(j.company))
        desc_t = set(_tokenize(j.description[:1500]))
        s = (0.45 * _overlap(q, title_t)
             + 0.25 * _overlap(q, skill_t)
             + 0.15 * _overlap(q, comp_t)
             + 0.10 * _overlap(q, loc_t)
             + 0.05 * _overlap(q, desc_t))
        if s <= 0:
            continue
        scored.append((s, j))
    scored.sort(key=lambda x: -x[0])
    return [j for _, j in scored[:k]]
