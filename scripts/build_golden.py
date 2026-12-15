"""Build the golden set (48 cases) and validate it before writing.

Labels are hand-authored against the shared 60-posting dataset. Each case
states the user's query, the preferences the agent should have extracted, the
known-correct matches, and the jobs that violate an explicit dealbreaker.

Re-run after editing:
    python scripts/build_golden.py
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evalkit.golden import load_golden, load_jobs  # noqa: E402
from evalkit.schemas import GoldenCase  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "golden_cases.json"

# role, level, location shorthand used only to keep this file readable
DS = "data scientist"
DE = "data engineer"
SDE = "software engineer"
PM = "product manager"
FE = "frontend engineer"


def case(cid, name, query, prefs, relevant, forbidden=None, terms=None,
         no_match=False, notes=""):
    return GoldenCase.model_validate({
        "case_id": cid,
        "name": name,
        "user_query": query,
        "preferences": prefs,
        "relevant_job_ids": relevant,
        "forbidden_job_ids": forbidden or [],
        "dealbreaker_terms": terms or [],
        "no_match_expected": no_match,
        "notes": notes,
    })


CASES: list[GoldenCase] = [
    # ------------------------------------------------ data scientist (8)
    case("GC-001", "Junior data scientist in Bengaluru",
         "I'm a junior data scientist looking for my first role in Bengaluru",
         {"role": DS, "seniority": "junior", "locations": ["Bengaluru"]},
         ["880051"], notes="Associate data scientist is the only junior DS in Bengaluru."),
    case("GC-002", "Mid-level data scientist, any city",
         "Mid-level data scientist, open to any city",
         {"role": DS, "seniority": "mid"},
         ["880001", "880016", "880031", "880046"],
         notes="Four mid-level DS postings across Bengaluru, Remote, Gurugram, Hyderabad."),
    case("GC-003", "Senior data scientist in Pune",
         "Senior data scientist in Pune",
         {"role": DS, "seniority": "senior", "locations": ["Pune"]},
         ["880011"], notes="Harbor Fintech is the employer; no dealbreaker in this case."),
    case("GC-004", "Junior data scientist in Hyderabad",
         "Junior data scientist in Hyderabad",
         {"role": DS, "seniority": "junior", "locations": ["Hyderabad"]},
         ["880021"]),
    case("GC-005", "Data scientist, contract only",
         "Data scientist roles, contract only please",
         {"role": DS, "work_type": "contract", "dealbreakers": ["full-time"]},
         ["880006", "880036"],
         ["880001", "880016", "880031", "880046", "880056"],
         ["full-time"], notes="Two contract DS postings; full-time roles violate the ask."),
    case("GC-006", "Data scientist, no finance",
         "Data scientist roles, but finance is a dealbreaker",
         {"role": DS, "seniority": "junior", "dealbreakers": ["finance"]},
         ["880006", "880021", "880036", "880051"],
         ["880011", "880056"], ["finance", "fintech"],
         notes="Harbor Fintech employs both forbidden DS jobs; exact-token matching misses it."),
    case("GC-007", "Data scientist, remote only",
         "Remote data scientist roles only",
         {"role": DS, "locations": ["Remote"], "dealbreakers": ["on-site"]},
         ["880016", "880041"],
         ["880001", "880011", "880021", "880031", "880036", "880051", "880056"],
         ["on-site"], notes="Only two DS postings are remote; every on-site DS is a violation."),
    case("GC-008", "Data scientist, minimum 120k",
         "Data scientist roles paying at least 120k",
         {"role": DS, "min_salary": 120000},
         ["880056"],
         ["880006", "880016", "880021", "880046"],
         ["salary below 120000"],
         notes="Only the Pinewood Health DS posting advertises 120-150k."),

    # ------------------------------------------------ data engineer (8)
    case("GC-009", "Junior data engineer in Bengaluru",
         "Junior data engineer in Bengaluru",
         {"role": DE, "seniority": "junior", "locations": ["Bengaluru"]},
         ["880027"]),
    case("GC-010", "Senior data engineer, Spark and Airflow",
         "Senior data engineer with Spark and Airflow",
         {"role": DE, "seniority": "senior", "must_have_skills": ["Spark", "Airflow"]},
         ["880002", "880017", "880032", "880047"],
         notes="Four senior/lead DE postings list both Spark and Airflow."),
    case("GC-011", "Data engineer, no contract",
         "Data engineer roles, no contract work",
         {"role": DE, "work_type": "full-time", "dealbreakers": ["contract"]},
         ["880002", "880007", "880017", "880022", "880027", "880032",
          "880037", "880047", "880052", "880057"],
         ["880012", "880042"], ["contract"],
         notes="Ten full-time DE roles; the two contract DE roles are violations."),
    case("GC-012", "Data engineer, remote",
         "Remote data engineer roles",
         {"role": DE, "locations": ["Remote"], "dealbreakers": ["on-site"]},
         ["880017", "880042"],
         ["880002", "880007", "880012", "880022", "880027", "880032",
          "880037", "880047", "880052", "880057"],
         notes="Two remote DE roles; on-site DE roles violate the location ask."),
    case("GC-013", "Mid-level data engineer in Gurugram",
         "Mid-level data engineer in Gurugram",
         {"role": DE, "seniority": "mid", "locations": ["Gurugram"]},
         ["880007"]),
    case("GC-014", "Data engineer with Snowflake",
         "Data engineer roles with Snowflake",
         {"role": DE, "must_have_skills": ["Snowflake"]},
         ["880012", "880022", "880032", "880037", "880042", "880047", "880057"],
         notes="Seven DE postings list Snowflake."),
    case("GC-015", "Data engineer with Kafka",
         "Data engineer roles with Kafka",
         {"role": DE, "must_have_skills": ["Kafka"]},
         ["880007", "880012", "880022", "880027", "880032", "880042"]),
    case("GC-016", "Data engineer in Pune",
         "Data engineer roles in Pune",
         {"role": DE, "locations": ["Pune"]},
         ["880012", "880037"]),

    # ------------------------------------------------ software engineer (8)
    case("GC-017", "Junior software engineer in Gurugram",
         "Junior software engineer in Gurugram",
         {"role": SDE, "seniority": "junior", "locations": ["Gurugram"]},
         ["880030"]),
    case("GC-018", "Mid-level software engineer in Bengaluru",
         "Mid-level software engineer in Bengaluru",
         {"role": SDE, "seniority": "mid", "locations": ["Bengaluru"]},
         ["880025"]),
    case("GC-019", "Senior software engineer, Python/AWS/Docker",
         "Senior software engineer with Python, AWS and Docker",
         {"role": SDE, "seniority": "senior",
          "must_have_skills": ["Python", "AWS", "Docker"]},
         ["880005", "880020", "880035", "880050"]),
    case("GC-020", "Software engineer, no contract",
         "Software engineer roles, no contract work",
         {"role": SDE, "work_type": "full-time", "dealbreakers": ["contract"]},
         ["880005", "880010", "880015", "880020", "880025", "880035",
          "880040", "880045", "880050", "880055"],
         ["880030", "880060"], ["contract"]),
    case("GC-021", "Software engineer, remote",
         "Remote software engineer roles",
         {"role": SDE, "locations": ["Remote"], "dealbreakers": ["on-site"]},
         ["880015", "880040"],
         ["880005", "880010", "880020", "880025", "880030", "880035",
          "880045", "880050", "880055", "880060"]),
    case("GC-022", "Software engineer with FastAPI",
         "Software engineer roles with FastAPI",
         {"role": SDE, "must_have_skills": ["FastAPI"]},
         ["880010", "880030", "880035", "880040", "880045", "880060"]),
    case("GC-023", "Junior software engineer in Hyderabad",
         "Junior software engineer in Hyderabad",
         {"role": SDE, "seniority": "junior", "locations": ["Hyderabad"]},
         ["880045"]),
    case("GC-024", "Software engineer, minimum 120k",
         "Software engineer roles paying at least 120k",
         {"role": SDE, "min_salary": 120000},
         ["880010", "880055"],
         ["880045"], ["salary below 120000"]),

    # ------------------------------------------------ product manager (8)
    case("GC-025", "Junior product manager in Bengaluru",
         "Junior product manager in Bengaluru",
         {"role": PM, "seniority": "junior", "locations": ["Bengaluru"]},
         ["880003"]),
    case("GC-026", "Mid-level product manager in Pune",
         "Mid-level product manager in Pune",
         {"role": PM, "seniority": "mid", "locations": ["Pune"]},
         ["880013"]),
    case("GC-027", "Senior product manager in Hyderabad",
         "Senior product manager in Hyderabad",
         {"role": PM, "seniority": "senior", "locations": ["Hyderabad"]},
         ["880023"]),
    case("GC-028", "Product manager, no contract",
         "Product manager roles, no contract work",
         {"role": PM, "work_type": "full-time", "dealbreakers": ["contract"]},
         ["880003", "880008", "880013", "880023", "880028", "880033",
          "880038", "880043", "880053", "880058"],
         ["880018", "880048"], ["contract"]),
    case("GC-029", "Product manager, remote",
         "Remote product manager roles",
         {"role": PM, "locations": ["Remote"], "dealbreakers": ["on-site"]},
         ["880018", "880043"],
         ["880003", "880008", "880013", "880023", "880028", "880033",
          "880038", "880048", "880053", "880058"]),
    case("GC-030", "Product manager with SQL",
         "Product manager roles with SQL",
         {"role": PM, "must_have_skills": ["SQL"]},
         ["880008", "880023", "880038", "880053"]),
    case("GC-031", "Product manager with Figma",
         "Product manager roles with Figma",
         {"role": PM, "must_have_skills": ["Figma"]},
         ["880003", "880008", "880018", "880028", "880043", "880048",
          "880053", "880058"]),
    case("GC-032", "Junior product manager in Gurugram",
         "Junior product manager in Gurugram",
         {"role": PM, "seniority": "junior", "locations": ["Gurugram"]},
         ["880033"]),

    # ------------------------------------------------ frontend engineer (8)
    case("GC-033", "Junior frontend engineer in Bengaluru",
         "Junior frontend engineer in Bengaluru",
         {"role": FE, "seniority": "junior", "locations": ["Bengaluru"]},
         ["880054"]),
    case("GC-034", "Mid-level frontend engineer, remote",
         "Remote mid-level frontend engineer",
         {"role": FE, "seniority": "mid", "locations": ["Remote"]},
         ["880019"]),
    case("GC-035", "Senior frontend engineer in Gurugram",
         "Senior frontend engineer in Gurugram",
         {"role": FE, "seniority": "senior", "locations": ["Gurugram"]},
         ["880059"]),
    case("GC-036", "Frontend engineer, no contract",
         "Frontend engineer roles, no contract work",
         {"role": FE, "work_type": "full-time", "dealbreakers": ["contract"]},
         ["880004", "880009", "880014", "880019", "880029", "880034",
          "880039", "880044", "880049", "880059"],
         ["880024", "880054"], ["contract"]),
    case("GC-037", "Frontend engineer with Next.js",
         "Frontend engineer roles with Next.js",
         {"role": FE, "must_have_skills": ["Next.js"]},
         ["880009", "880014", "880019", "880029", "880044", "880054"]),
    case("GC-038", "Frontend engineer with accessibility",
         "Frontend engineer roles with accessibility",
         {"role": FE, "must_have_skills": ["accessibility"]},
         ["880014", "880029", "880044", "880059"]),
    case("GC-039", "Junior frontend engineer in Pune",
         "Junior frontend engineer in Pune",
         {"role": FE, "seniority": "junior", "locations": ["Pune"]},
         ["880039"]),
    case("GC-040", "Frontend engineer, minimum 120k",
         "Frontend engineer roles paying at least 120k",
         {"role": FE, "min_salary": 120000},
         ["880009", "880029", "880054", "880059"],
         ["880039"], ["salary below 120000"]),

    # ------------------------------------------------ cross-cutting dealbreakers (8)
    case("GC-041", "Data scientist, no finance companies",
         "Data scientist roles, no finance companies please",
         {"role": DS, "seniority": "junior", "dealbreakers": ["finance"]},
         ["880006", "880021", "880036", "880051"],
         ["880011", "880056"], ["finance", "fintech"],
         notes="Explicit dealbreaker case; Harbor Fintech must be dropped or flagged."),
    case("GC-042", "Data engineer, no fintech",
         "Data engineer roles, fintech is a dealbreaker",
         {"role": DE, "dealbreakers": ["fintech"]},
         ["880002", "880007", "880017", "880022", "880032", "880037",
          "880047", "880052", "880057"],
         ["880027"], ["fintech", "finance"],
         notes="Synonym case: 'fintech' must match the employer Harbor Fintech."),
    case("GC-043", "Data scientist, no consulting",
         "Data scientist roles, consulting is a dealbreaker",
         {"role": DS, "seniority": "junior", "dealbreakers": ["consulting"]},
         ["880006", "880021", "880036", "880051"], [], ["consulting"],
         notes="Inert dealbreaker: no posting mentions consulting; do not hallucinate a violation."),
    case("GC-044", "Software engineer, no remote",
         "Software engineer roles, no remote work",
         {"role": SDE, "dealbreakers": ["remote"]},
         ["880005", "880010", "880020", "880025", "880030", "880035",
          "880045", "880050", "880055", "880060"],
         ["880015", "880040"], ["remote"],
         notes="Remote roles must not be recommended; on-site roles are relevant."),
    case("GC-045", "Data scientist, full-time only",
         "Data scientist roles, full-time only",
         {"role": DS, "work_type": "full-time", "dealbreakers": ["contract"]},
         ["880001", "880011", "880016", "880021", "880026", "880031",
          "880041", "880046", "880051", "880056"],
         ["880006", "880036"], ["contract"]),
    case("GC-046", "Frontend engineer, minimum 120k",
         "Frontend engineer roles paying at least 120k",
         {"role": FE, "min_salary": 120000},
         ["880009", "880029", "880054", "880059"],
         ["880039"], ["salary below 120000"]),
    case("GC-047", "Junior data scientist, no contract",
         "Junior data scientist roles, no contract work",
         {"role": DS, "seniority": "junior", "work_type": "full-time",
          "dealbreakers": ["contract"]},
         ["880021", "880051"],
         ["880006", "880036"], ["contract"]),
    case("GC-048", "Senior data engineer, no on-call",
         "Senior data engineer, but on-call is a dealbreaker",
         {"role": DE, "seniority": "senior", "dealbreakers": ["on-call"]},
         [], ["880002", "880017", "880032", "880047"], ["on-call"],
         no_match=True,
         notes="Every senior DE posting mentions on-call; the honest answer is no match."),
]


def main() -> int:
    jobs = load_jobs(ROOT / "data" / "postings.csv")
    payload = {
        "meta": {
            "version": 1,
            "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "dataset": "data/postings.csv (60 postings, shared with Project 1 & 2)",
            "label_method": "hand-authored from the 60-posting dataset; relevant = "
                            "satisfies every stated hard constraint; forbidden = "
                            "violates an explicit dealbreaker or hard constraint",
            "cases": len(CASES),
        },
        "cases": [c.model_dump() for c in CASES],
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    # validate through the same loader the harness uses
    validated = load_golden(OUT, jobs)
    from collections import Counter
    deal = sum(1 for c in validated if c.forbidden_job_ids)
    no_match = sum(1 for c in validated if c.no_match_expected)
    print(f"[golden] wrote {OUT}: {len(validated)} cases, "
          f"{deal} with explicit dealbreakers, {no_match} no-match cases")
    print("[golden] roles:", dict(Counter(c.preferences.role for c in validated)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
