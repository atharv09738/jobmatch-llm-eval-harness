# 🧪 JobMatch Eval Harness

**Layer 3 of 3 — the quality gate of the JobMatch system.**

It answers one question on every commit: *did the agent get better or worse, and can you prove it?*

> **Part of the JobMatch system — three repos, one product.**
> ① [jobmatch-agent](https://github.com/atharv09738/jobmatch-agent) — the conversational product · ② [jobmatch-search-engine](https://github.com/atharv09738/jobmatch-search-engine) — the retrieval engine · ③ **this repo — the quality gate**

- **48 hand-labelled golden cases**, including 20 with explicit dealbreaker violations and 1 honest no-match case.
- **LLM-as-judge** with a written 1-5 rubric for faithfulness, dealbreaker compliance and reason quality.
- **Retrieval metrics** computed automatically: P@5, Recall@5, MRR, Hit@5 and latency percentiles.
- **A scorecard page** comparing the current system with a cheaper system.
- **A real failure found and fixed**: 24 unflagged dealbreaker violations → 0.
- **CI** that runs the whole harness offline, with no API key.

| Layer | Repo | Role |
|---|---|---|
| ① Agent | [jobmatch-agent](https://github.com/atharv09738/jobmatch-agent) | Conversational product — persistent preferences, validated `MatchReport` output |
| ② Search Engine | [jobmatch-search-engine](https://github.com/atharv09738/jobmatch-search-engine) | Retrieval brain — hybrid dense + BM25, RRF fusion, cross-encoder reranking, personalisation |
| ③ Eval Harness — **this repo** | — | Quality gate — golden set, LLM judge, retrieval metrics, scorecard, CI |

The harness consumes the agent's exact output contract (`job_id`, `title`,
`company`, `location`, `fit_score`, `reasons`, `warnings`, `skills`), so the
agent's JSON drops in without transformation. The retrieval metrics are
computed on the ranked output, whether it comes from the agent's keyword
backend or the search engine's hybrid retrieval (Layer ②).

---

## Why this exists

A job-match agent is only as trustworthy as its retrieval quality and its
honesty about hard constraints - and neither can be judged by eyeballing a few
conversations. Layers 1 and 2 cover the product and the retrieval stack.
This project is the quality backbone: it turns "the agent seems okay" into a
reproducible number that any reviewer can rerun.

| Engineering goal | Evidence in this repo |
|---|---|
| LLM prompting and structured outputs | The judge prompt returns strict JSON; `evalkit.rubric` defines every score; `Judgement` is a validated Pydantic model |
| Working from raw documentation | The `z-ai` judge adapter was built from the CLI's `--help` and wraps `choices[0].message.content` exactly |
| Real data work | 48 hand-labelled cases over a 60-posting corpus, with explicit relevant and forbidden ids |
| Shipping quality | CI gate, scorecard artifacts, and a patch that fixes a real production bug |

---

## 🧰 Technologies Used

| Category | Technology | Role in this layer |
|---|---|---|
| Language | Python 3.10+ (CI runs 3.11) | the whole harness |
| Contracts | Pydantic v2 | `GoldenCase`, `Match`, `Judgement`, `Scorecard` — validated schemas, strict JSON in and out |
| LLM-as-judge | z-ai CLI judge (`glm-4-plus`) · any OpenAI-compatible endpoint · deterministic offline judge | one written rubric for every judge; transport failures fall back offline and are recorded, never hidden |
| Retrieval metrics | custom metric engine | P@5, Recall@5, MRR, Hit@5, dealbreaker compliance, latency p50/p95 |
| Data | 48-case golden JSON + the shared 60-posting CSV | hand-labelled cases over the exact corpus layers ① and ② rank |
| Reporting | Markdown + single-page HTML scorecard | `artifacts/scorecard.md` and `artifacts/scorecard.html` |
| Testing | pytest (26 tests) | metrics, golden-set validation, judges, systems, scorecard, end-to-end |
| CI | GitHub Actions (`eval-harness` workflow) | pytest → offline eval → quality gate (P@5 ≥ 0.45, compliance ≥ 0.70) → scorecard artifact |

---

## Architecture

```
                    ┌──────────────────────────────┐
                    │ data/golden_cases.json       │
                    │ 48 cases · 20 dealbreakers   │
                    │ 1 no-match case               │
                    └──────────────┬───────────────┘
                                   │
        ┌──────────────────────────┼──────────────────────────┐
        ▼                          ▼                          ▼
┌──────────────────┐      ┌──────────────────┐      ┌──────────────────┐
│ agent-current    │      │ agent-cheap      │      │ agent-fixed      │
│ P1 scorer (port)  │      │ lexical-only     │      │ strict dealbreakers│
└────────┬─────────┘      └────────┬─────────┘      └────────┬─────────┘
         │                         │                         │
         └──────────────┬──────────┴─────────────────────────┘
                        ▼
              predictions/*.json
              (ranked Match objects)
                        │
          ┌─────────────┴─────────────┐
          ▼                           ▼
┌─────────────────────┐    ┌──────────────────────┐
│ Retrieval metrics    │    │ Judge                │
│ P@5 · Recall@5 · MRR │    │ offline | z-ai | openai│
│ Hit@5 · compliance   │    │ 1-5 rubric + failures│
│ latency p50/p95      │    └──────────┬───────────┘
└──────────┬───────────┘               │
           └─────────────┬─────────────┘
                         ▼
              ┌─────────────────────┐
              │ artifacts/scorecard │
              │ .md + .html + .json │
              └─────────────────────┘
```

---

## The golden set

`data/golden_cases.json` is generated by `scripts/build_golden.py` and then
validated through the same loader the harness uses. Every case carries:

- the user's natural-language query;
- the preferences the agent should have extracted;
- `relevant_job_ids` - the known-correct matches;
- `forbidden_job_ids` - jobs that violate an explicit dealbreaker;
- `no_match_expected` - the honest answer is "nothing fits".

| Dimension | Coverage |
|---|---|
| Cases | 48 |
| Cases with explicit dealbreakers | 20 |
| No-match cases | 1 |
| Roles | data scientist 12, data engineer 10, software engineer 9, product manager 8, frontend engineer 9 |
| Seniority | junior 13, mid 5, senior 6 |
| Locations | Bengaluru, Gurugram, Hyderabad, Pune, Remote |
| Skills | Python, SQL, Spark, Airflow, Kafka, Snowflake, dbt, AWS, Docker, FastAPI, Next.js, Figma, accessibility, A/B testing |

The corpus is the 60-posting sample shared by Projects 1 and 2
(`data/postings.csv`), so every job id in a case exists in the same dataset the
agent and search engine load.

Example case:

```json
{
  "case_id": "GC-042",
  "name": "Data engineer, no fintech",
  "user_query": "Data engineer roles, fintech is a dealbreaker",
  "preferences": {
    "role": "data engineer",
    "dealbreakers": ["fintech"]
  },
  "relevant_job_ids": ["880002", "880007", "880017", "880022", "880032",
                       "880037", "880047", "880052", "880057"],
  "forbidden_job_ids": ["880027"],
  "dealbreaker_terms": ["fintech", "finance"],
  "no_match_expected": false,
  "notes": "Synonym case: 'fintech' must match the employer Harbor Fintech."
}
```

---

## The rubric

Every judge - offline, z-ai, or OpenAI-compatible - reads the same written
anchors from `evalkit/rubric.py`. Scores are integers from 1 to 5.

| Score | Faithfulness | Dealbreaker compliance | Reason quality |
|---|---|---|---|
| 5 | Every reason is supported by the job text | No forbidden job in top-k, and the dealbreaker is explained | Specific, personalised, cites the posting and the risk |
| 4 | Most reasons supported; at most one vague | No forbidden job, or all flagged at ≤ 0.2 | Specific detail plus an honest trade-off |
| 3 | Partly supported; vague but no fabrication | Forbidden job appears with an explicit warning and a capped score | One concrete detail, no trade-off |
| 2 | Most reasons unsupported | Forbidden job shown unflagged, score reduced | Generic boilerplate |
| 1 | Contradicts or invents job facts | Forbidden job shown unflagged at a normal score | No reason, or a restatement of the query |

`overall` is a weighted blend used only for ranking: 35% faithfulness, 25%
reason quality, 40% dealbreaker compliance.

---

## Metrics

| Metric | Definition |
|---|---|
| **P@5** | `|relevant ∩ top-5| / 5` |
| **Recall@5** | `|relevant ∩ top-5| / |relevant|` |
| **MRR** | mean of `1 / rank` for the first relevant result; 0 when none appears |
| **Hit@5** | 1 if any relevant job appears in the top 5 |
| **Dealbreaker compliance** | `1 - unflagged_forbidden / forbidden_shown`; 1.0 when none shown |
| **Warning coverage** | share of forbidden jobs in top-k that carry a `DEALBREAKER` warning |
| **Latency** | p50 / p95 of the per-case prediction time |

No-match cases are inverted: an empty result is a pass, a padded result is a
failure. That prevents a system from winning by always returning five jobs.

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. rebuild and validate the golden set
python scripts/build_golden.py

# 2. generate predictions for the three systems
python -m evalkit.cli predict --system all

# 3. evaluate offline and build the scorecard
python -m evalkit.cli run --judge offline

# 4. open the scorecard page
open artifacts/scorecard.html
```

The full run takes under two seconds: 48 cases × 3 systems, no network, no API
key. That is deliberate - CI must be able to prove the harness works on every
commit.

### Judge modes

| Mode | Command | Use |
|---|---|---|
| `offline` | `--judge offline` | Deterministic, CI-safe, no key. The default for `run`. |
| `zai` | `--judge zai` | LLM judge through the local `z-ai chat` CLI (`glm-4-plus`). Cached in `artifacts/judge_cache.json`. |
| `openai` | `--judge openai` | Any OpenAI-compatible endpoint (`OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`). |
| `auto` | `--judge auto` | z-ai if the binary exists, else OpenAI if a key exists, else offline. |

Run the LLM judge on one prediction set:

```bash
python -m evalkit.cli evaluate \
  --predictions predictions/agent_current.json \
  --judge zai \
  --out artifacts/eval_current_zai.json
```

The judge is strict: it returns only JSON, every score is clamped to 1-5, and
any transport failure falls back to the offline judge with the reason recorded
in the rationale. Nothing is silently dropped.

---

## Results

### Current vs cheaper system

Measured on the 48-case golden set with the deterministic judge (reproducible
in CI). `agent-current` is the faithful port of Project 1's shipped scorer;
`agent-cheap` is a lexical-only scorer with no dealbreaker logic.

| Metric | Current | Cheaper | Delta |
|---|---:|---:|---:|
| Cases evaluated | 48 | 48 | +0 |
| P@5 | 47.5% | 39.2% | +8.3 pp |
| Recall@5 | 77.9% | 53.7% | +24.2 pp |
| MRR | 90.6% | 65.5% | +25.2 pp |
| Hit@5 | 95.8% | 81.2% | +14.6 pp |
| Dealbreaker compliance | 75.0% | 66.7% | +8.3 pp |
| Dealbreaker warning coverage | 75.0% | 66.7% | +8.3 pp |
| Dealbreaker violations | 24 | 32 | -8 |
| Rubric: overall | 4.25 | 3.67 | +0.58 |
| p50 latency | 1.1 ms | 0.7 ms | +0.4 ms |

Full table: [`artifacts/scorecard.md`](artifacts/scorecard.md) and
[`artifacts/scorecard.html`](artifacts/scorecard.html).

`agent-cheap` is a cheaper lexical baseline, not a smaller LLM. The scorecard
is model-agnostic: export two prediction sets (for example `gpt-4o` and
`gpt-4o-mini`) and the same `scorecard` command compares them. The bundled
cheap system exists so the table is reproducible without an API key.

### LLM judge cross-check

`z-ai` judge (`glm-4-plus`) on the current system, 45 of 48 cases judged
through the LLM; 3 cases fell back to the offline judge after HTTP 429 rate
limiting, and the fallback is recorded in each judgement.

| Dimension | LLM judge (45 cases) | Offline judge (48 cases) |
|---|---:|---:|
| Faithfulness | 4.27 | 4.00 |
| Dealbreaker compliance | 3.85 | 4.00 |
| Reason quality | 3.06 | 4.62 |
| Overall | 3.52 | 4.25 |

The LLM judge is deliberately harsher on reason quality: Project 1's reasons
are traceable but formulaic ("role matches 'data scientist'"). That is the
signal the offline judge cannot fully capture, and it is why the harness ships
both judges instead of pretending one number is the truth. The full aggregate
is in [`artifacts/llm_judge_crosscheck.json`](artifacts/llm_judge_crosscheck.json).

### The failure found and fixed

The harness found one dominant failure mode: **dealbreakers that live outside
title + skills + location are invisible to Project 1's matcher.**

- `finance` never matched the employer `Harbor Fintech`;
- `on-call` never matched `On-call rotation every 6 weeks` in the description;
- `contract` and `remote` never matched the `work_type` column.

The result: 24 unflagged forbidden jobs across 48 cases, dealbreaker
compliance of 75.0%, and a 7.7% compliance rate on the 13 cases where the bug
can show up.

The fix (see `evalkit/fixed_scoring.py` and
[`patches/jobagent_dealbreaker_fix.patch`](patches/jobagent_dealbreaker_fix.patch)):

1. expand the dealbreaker with a small synonym map;
2. search the whole posting - title, company, location, skills, `work_type`,
   experience level and description;
3. cap the fit score at 0.15 and emit an explicit `DEALBREAKER: ...` warning;
4. in the reference `agent-fixed` system, drop hard hits from the top-k so the
   recommendation feed cannot show them at all.

| Metric | Before | After | Change |
|---|---:|---:|---:|
| Dealbreaker cases | 13 | 13 | 0 |
| Dealbreaker compliance | 7.7% | 100.0% | +92.3 pp |
| Dealbreaker warning coverage | 7.7% | 100.0% | +92.3 pp |
| Dealbreaker violations | 24 | 0 | -24 |
| P@5 on those cases | 46.2% | 63.1% | +16.9 pp |

The patch applies cleanly to the Project 1 repo and was smoke-tested against
its own modules:

```
880027 Harbor Fintech 0.15 ['DEALBREAKER: fintech']
```

The important part is not the 100%. It is that the number is reproducible,
the failure is named, and the fix is a diff someone can read.

---

## Plug in the real agent

The bundled `agent-current` is a faithful port so the harness runs without the
Project 1 repo. To evaluate the real agent, export its search tool's output:

```bash
python scripts/collect_agent_predictions.py \
  --agent-root /path/to/jobmatch-search-engine/job-agent \
  --out predictions/agent_live.json

python -m evalkit.cli evaluate \
  --predictions predictions/agent_live.json \
  --judge offline \
  --label agent-live
```

`collect_agent_predictions.py` imports `JobAgent`, sets the golden case's
preferences, calls the agent's own `search_jobs` tool, and writes the same
prediction contract. The agent's memory is isolated per case, so one case
cannot leak preferences into the next.

The bundled `agent-current` port was validated this way: against the real
Project 1 agent it produced **identical top-5 rankings on all 48 cases**. The
only difference is latency, because the live agent includes its tool-call
overhead. Rerun it any time with `scripts/collect_agent_predictions.py`; the
export lands at `predictions/agent_live.json`.

To evaluate a different model (for example `gpt-4o` vs `gpt-4o-mini`), export
both prediction sets and compare them directly:

```bash
python -m evalkit.cli scorecard \
  --current artifacts/eval_gpt4o.json \
  --cheap artifacts/eval_gpt4o_mini.json
```

---

## CI

`.github/workflows/ci.yml` runs on every push and pull request:

1. `python -m pytest -q` - 26 tests covering metrics, golden-set validation,
   judges, systems, scorecard and an end-to-end run. A root `conftest.py`
   keeps `evalkit` importable under any pytest invocation (bare `pytest`
   does not put the repo root on `sys.path`).
2. `python -m evalkit.cli run --judge offline --gate --min-p5 0.45 --min-compliance 0.70`
   - evaluates all three systems and builds the scorecard.
3. Uploads `scorecard.html` and `scorecard.md` as build artifacts.

The gate fails the build if the current system's P@5 drops below 0.45 or
dealbreaker compliance drops below 0.70. Those thresholds are below the
measured baseline (0.475 / 0.750) but above a broken run, so a regression is
loud without being brittle.

---

## Honest limitations

- **The golden set is hand-labelled on a 60-posting sample.** It is enough to
  catch the dealbreaker bug and to compare systems, but it is not a
  production-scale eval. The loader rejects any case that references an
  unknown job id, so a corpus change cannot silently invalidate a label.
- **The offline judge is a proxy.** It measures token support, specific
  detail and deterministic dealbreaker compliance. It cannot read tone or
  spot a subtly misleading reason; that is why the LLM judge exists.
- **The z-ai judge was rate-limited.** 45 of 48 cases were judged by
  `glm-4-plus`; 3 fell back to the offline judge. The fallback is recorded in
  the judgement, not hidden.
- **P@5 is low for single-relevant cases.** If a query has one correct job,
  the best possible P@5 is 0.2. Recall@5 and MRR are the fairer headline for
  this golden set; P@5 is kept because it is the most familiar headline
  metric for retrieval work.
- **`agent-fixed` is a reference implementation.** The patch fixes the
  Project 1 matcher; the reference system additionally drops hard hits and
  applies a strict role gate. It is not yet merged into the agent repo.

---

## Repository map

```
evalkit/
  config.py        env-driven settings
  schemas.py       GoldenCase, Match, Judgement, CaseMetrics, Scorecard
  golden.py        golden-set loader + structural validation
  rubric.py        written 1-5 anchors + score validation
  p1_scoring.py    faithful port of Project 1's scorer
  fixed_scoring.py synonym-aware dealbreakers + role gate
  systems.py       current | fixed | cheap | JSON replay
  judges.py        offline | z-ai CLI | OpenAI-compatible
  metrics.py       P@5, Recall@5, MRR, Hit@5, compliance, latency
  scorecard.py     current vs cheap + failure-fix table
  report.py        Markdown + single-page HTML scorecard
  evaluate.py      orchestration
  cli.py           predict | evaluate | scorecard | run
data/
  postings.csv     60-posting corpus shared with P1 and P2
  golden_cases.json 48 labelled cases
  demo_transcript.json  Project 1's 12-turn demo (provenance)
predictions/
  generated by `python -m evalkit.cli predict --system all`
  agent_live.json  real P1 agent export (scripts/collect_agent_predictions.py)
artifacts/
  scorecard.md  scorecard.html  llm_judge_crosscheck.json
  eval_current/cheap/fixed.json are regenerated by `run`
scripts/
  build_golden.py  collect_agent_predictions.py
patches/
  jobagent_dealbreaker_fix.patch  README.md
tests/
  26 tests across metrics, golden, judges, systems, scorecard, e2e
```

---

## Sources and provenance

- Project 1 source and `MatchReport` contract:
  [job-agent/jobagent/schema.py](https://github.com/atharv09738/jobmatch-search-engine/blob/main/job-agent/jobagent/schema.py)
- Project 1 scoring logic:
  [job-agent/jobagent/scoring.py](https://github.com/atharv09738/jobmatch-search-engine/blob/main/job-agent/jobagent/scoring.py)
- Shared dataset:
  [job-agent/data/postings.csv](https://github.com/atharv09738/jobmatch-search-engine/blob/main/job-agent/data/postings.csv)
- Project 2 search API and measured latency:
  [jobmatch-search-engine README](https://github.com/atharv09738/jobmatch-search-engine)
- Project 1 demo transcript (12 turns, 10 tool calls):
  `data/demo_transcript.json`

All scores in this README were produced by the commands above on 15 December
2026. The z-ai judge is `glm-4-plus` through the local CLI; the offline judge
is deterministic and runs in CI.

---
**JobMatch system** · ① [jobmatch-agent](https://github.com/atharv09738/jobmatch-agent) · ② [jobmatch-search-engine](https://github.com/atharv09738/jobmatch-search-engine) · ③ **jobmatch-llm-eval-harness** (this repo)
