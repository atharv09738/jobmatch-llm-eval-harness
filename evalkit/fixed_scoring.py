"""The fix the harness proves: strict, morphology-aware dealbreakers.

Project 1 matches dealbreakers with exact token subsets of the job title,
skills and location only. That misses:
  * "finance" vs the employer "Harbor Fintech" (a different token),
  * "on-call" vs "on-call rotation" in the description,
  * dealbreakers that only appear in the company name or description.

Elip's product thesis is that the agent *drops* anything crossing a
dealbreaker. This module implements that behaviour: expand the term with a
small synonym map, search the whole posting, and remove hard hits from the
recommendation set. The strict variant is what the scorecard calls
`agent-fixed`.
"""
from __future__ import annotations

from . import p1_scoring
from .schemas import Job, Match, Preferences

SYNONYMS: dict[str, tuple[str, ...]] = {
    "finance": ("finance", "fintech", "financial", "banking", "bank"),
    "fintech": ("fintech", "finance", "financial"),
    "consulting": ("consulting", "consultancy", "consultant", "consultancies"),
    "consultant": ("consultant", "consulting", "consultancy"),
    "on-call": ("on-call", "on call", "oncall"),
    "on call": ("on call", "on-call", "oncall"),
    "oncall": ("oncall", "on call", "on-call"),
    "crypto": ("crypto", "cryptocurrency", "blockchain"),
}

_PREFIXES = ("no ", "not ", "nothing ", "avoid ", "hate ")


def _clean(term: str) -> str:
    t = " ".join(str(term).lower().replace("_", " ").split())
    for p in _PREFIXES:
        if t.startswith(p):
            t = t[len(p):]
    for suffix in (" jobs", " roles", " companies", " work", " positions"):
        if t.endswith(suffix):
            t = t[: -len(suffix)]
    return t.strip(" .,;")


def variants(term: str) -> list[str]:
    base = _clean(term)
    if not base:
        return []
    out = [base]
    out.extend(SYNONYMS.get(base, ()))
    if base.endswith("s") and base[:-1] in SYNONYMS:
        out.extend(SYNONYMS[base[:-1]])
    return list(dict.fromkeys(out))


def violations(prefs: Preferences, job: Job) -> list[str]:
    """Return the dealbreaker labels that this job trips."""
    blob = p1_scoring._tok(" ".join([
        job.title, job.company, job.location,
        " ".join(job.skills), job.work_type, job.experience_level,
        job.description[:2000],
    ]))
    hits: list[str] = []
    for term in prefs.dealbreakers or []:
        cleaned = _clean(term)
        if not cleaned:
            continue
        low = cleaned.lower()
        if low.startswith("location:") and low[9:].strip():
            if p1_scoring._tok(low[9:]) <= p1_scoring._tok(job.location):
                hits.append(term)
            continue
        if low.startswith("role:") and low[5:].strip():
            if p1_scoring._tok(low[5:]) <= p1_scoring._tok(job.title):
                hits.append(term)
            continue
        if low in {"remote work", "no remote", "wfh", "work from home"}:
            if "remote" in blob:
                hits.append(term)
            continue
        if low in {"on-site", "onsite", "office"}:
            # "no on-site" means every non-remote job is a hard violation
            if "remote" not in blob:
                hits.append(term)
            continue
        term_tokens: set[str] = set()
        for v in variants(term):
            term_tokens |= p1_scoring._tok(v)
        # "on call" splits into {on, call}; require the distinctive token
        if "call" in term_tokens and "call" in blob:
            hits.append(term)
            continue
        if term_tokens & blob:
            hits.append(term)
    return list(dict.fromkeys(hits))


def score_job_fixed(prefs: Preferences, job: Job) -> Match:
    """Project 1's score, then cap + explicit warning when a hit is found."""
    base = p1_scoring.score_job(prefs, job)
    hits = violations(prefs, job)
    if not hits:
        return base
    warning = f"DEALBREAKER: {', '.join(hits)}"
    warnings = [warning] + [w for w in base.warnings if w != warning]
    return base.model_copy(update={
        "fit_score": min(base.fit_score, 0.15),
        "warnings": warnings[:4],
    })


def _role_ok(prefs: Preferences, job: Job) -> bool:
    """Strict role gate: at least 60% of the role words must be in the title.

    This is what turns 'senior data engineer' away from data-scientist
    postings that only share the word 'data'.
    """
    if not prefs.role:
        return True
    rt = p1_scoring._tok(prefs.role)
    tt = p1_scoring._tok(job.title)
    return len(rt & tt) / len(rt) >= 0.6 if rt else True


def rank_fixed(prefs: Preferences, jobs: list[Job], limit: int = 5) -> list[Match]:
    """Score, then drop hard dealbreaker hits; empty if everything trips."""
    scored = [(score_job_fixed(prefs, j), j) for j in jobs]
    clean = [m for m, j in scored
             if not violations(prefs, j) and _role_ok(prefs, j)]
    clean.sort(key=lambda r: -r.fit_score)
    return clean[:limit]
