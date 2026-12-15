# Scorecard: current vs cheaper system

Generated: 2026-12-15T05:53:52+00:00  
Current: `agent-current`  |  Cheaper: `agent-cheap`

## Current vs cheaper

| Metric | Current | Cheaper | Delta |
|---|---:|---:|---:|
| Cases evaluated | 48 | 48 | +0 |
| P@5 | 47.5% | 39.2% | +8.3 pp |
| Recall@5 | 77.9% | 53.7% | +24.2 pp |
| MRR | 90.6% | 65.5% | +25.2 pp |
| Hit@5 | 95.8% | 81.2% | +14.6 pp |
| Dealbreaker compliance | 75.0% | 66.7% | +8.3 pp |
| Dealbreaker warning coverage | 75.0% | 66.7% | +8.3 pp |
| Dealbreaker violations (count) | 24.0 | 32.0 | -8.0 |
| Rubric: faithfulness | 4.00 | 4.00 | +0.00 |
| Rubric: dealbreaker compliance | 4.00 | 3.67 | +0.33 |
| Rubric: reason quality | 4.62 | 4.00 | +0.62 |
| Rubric: overall | 4.25 | 3.67 | +0.58 |
| p50 latency (ms) | 1.1 | 0.7 | +0.4 |
| p95 latency (ms) | 1.2 | 0.7 | +0.4 |

## Failure fix: current vs fixed

| Metric | Current | Fixed | Delta |
|---|---:|---:|---:|
| Dealbreaker cases | 13 | 13 | +0 |
| Dealbreaker compliance | 7.7% | 100.0% | +92.3 pp |
| Dealbreaker warning coverage | 7.7% | 100.0% | +92.3 pp |
| Dealbreaker violations (count) | 24.0 | 0.0 | +24.0 |
| P@5 on those cases | 46.2% | 63.1% | +16.9 pp |

## Notes

- P@5, MRR and Hit@5 are computed against hand-labelled relevant ids; they are retrieval metrics, not judge opinions.
- Compliance counts a forbidden job as a violation only when it appears without a dealbreaker warning and with fit_score > 0.2.
- Rubric scores are 1-5 means over the judged cases; see rubric.py for the written anchors.
