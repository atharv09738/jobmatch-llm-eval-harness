# Patch: fix Project 1's dealbreaker matcher

`jobagent_dealbreaker_fix.patch` is a real, appliable patch for the Project 1
repo (`atharv09738/Semantic-Job-Search-and-Matching`, path
`job-agent/jobagent/scoring.py`). It is the same root-cause fix that the
harness's `agent-fixed` system proves with numbers.

## What was wrong

`score_job` matched dealbreakers against **title + skills + location only**,
using exact token subsets:

```python
blob = _tok(job.title + " " + " ".join(job.skills) + " " + job.location)
if dbt and dbt <= blob:
    raw = min(raw, 0.15)
```

Three classes of dealbreaker are invisible to that blob:

| Dealbreaker | Where it actually lives | Result before |
|---|---|---|
| `finance` | employer `Harbor Fintech` | no match, full score |
| `on-call` | `On-call rotation every 6 weeks` in the description | no match, full score |
| `contract` / `remote` | `work_type` column | no match, full score |

## What the patch does

1. Adds a small synonym map (`finance` ↔ `fintech`, `on-call` ↔ `on call`,
   `consulting` ↔ `consultancy`).
2. Adds `dealbreaker_hits(prefs, job)`, which searches **title, company,
   location, skills, work_type, experience_level and description**.
3. Replaces the five-branch loop in `score_job` with one call:
   `for db in dealbreaker_hits(prefs, job)`, keeping the existing
   `fit_score` cap at `0.15` and the explicit `DEALBREAKER: ...` warning.
   Nothing is dropped silently - the warning stays in the report.

## Apply and verify

```bash
git clone https://github.com/atharv09738/Semantic-Job-Search-and-Matching
cd Semantic-Job-Search-and-Matching
git apply path/to/jobagent_dealbreaker_fix.patch
```

Smoke test (with the repo's own modules):

```python
from jobagent.data import load_jobs
from jobagent.schema import Preferences
from jobagent.scoring import score_job

jobs, _ = load_jobs()
harbor = next(j for j in jobs if j.job_id == "880027")
report = score_job(
    Preferences(user="x", role="data engineer", dealbreakers=["fintech"]),
    harbor,
)
print(report.fit_score, report.warnings)
# 0.15 ['DEALBREAKER: fintech']
```

## What the harness measures after the fix

On the 13 golden cases where the shipped agent can fail:

| Metric | Before | After (patch logic) |
|---|---:|---:|
| Dealbreaker compliance | 7.7% | 100.0% |
| Dealbreaker violations | 24 | 0 |
| P@5 on those cases | 46.2% | 63.1% |

The patch keeps Project 1's "cap and warn, never silently drop" contract. The
harness's `agent-fixed` reference goes one step further and drops hard hits
from the recommendation set, which is the behaviour Elip's product thesis
describes. Either way, the harness catches the regression on every commit.
