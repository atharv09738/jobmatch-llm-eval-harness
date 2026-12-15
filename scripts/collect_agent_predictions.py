"""Collect predictions from the real Project 1 agent.

This is the bridge between the harness and the live agent. It imports the
agent's own `JobAgent`, isolates memory per golden case, calls the agent's own
`search_jobs` tool, and writes the harness prediction contract.

    python scripts/collect_agent_predictions.py \
        --agent-root /path/to/Semantic-Job-Search-and-Matching/job-agent \
        --backend keyword \
        --out predictions/agent_live.json

The agent's search tool returns Project 1's `MatchReport`; this script only
re-serialises it into the harness `Match` shape. Nothing is recomputed here.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evalkit.golden import load_golden, load_jobs  # noqa: E402
from evalkit.schemas import CasePrediction, Match, PredictionFile  # noqa: E402


def collect(agent_root: Path, backend: str, cases_path: Path,
            postings_path: Path, out_path: Path) -> PredictionFile:
    agent_root = agent_root.resolve()
    if not agent_root.exists():
        raise FileNotFoundError(f"agent root not found: {agent_root}")
    sys.path.insert(0, str(agent_root))

    try:
        from jobagent.agent import JobAgent
        from jobagent.schema import Preferences
    except Exception as exc:  # pragma: no cover - depends on the external repo
        raise RuntimeError(
            f"could not import JobAgent from {agent_root}: {exc}\n"
            "Clone https://github.com/atharv09738/"
            "Semantic-Job-Search-and-Matching and pass its job-agent folder.") from exc

    cases = load_golden(cases_path, load_jobs(postings_path))
    predictions: dict[str, CasePrediction] = {}
    for case in cases:
        t0 = time.perf_counter()
        agent = JobAgent(user=f"eval-{case.case_id}", backend=backend)
        # The golden case carries the ground-truth slots; skip the intent
        # parser so a parser bug does not mask a ranking bug.
        agent.tools.prefs = Preferences(
            user=f"eval-{case.case_id}",
            **case.preferences.model_dump(exclude_none=True))
        result = agent.tools.call("search_jobs", query=case.user_query, k=5)
        matches: list[Match] = []
        if result.ok and getattr(result.data, "matches", None):
            matches = [Match.model_validate(m.model_dump())
                       for m in result.data.matches]
        predictions[case.case_id] = CasePrediction(
            case_id=case.case_id,
            query=case.user_query,
            matches=matches,
            latency_ms=round((time.perf_counter() - t0) * 1000, 3),
            system="agent-live",
        )
        print(f"[agent] {case.case_id:6s} {len(matches)} matches "
              f"({predictions[case.case_id].latency_ms:.1f} ms)")

    payload = PredictionFile(
        system="agent-live", model=f"jobagent-{backend}",
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        cases=predictions)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(payload.model_dump_json(indent=2), encoding="utf-8")
    print(f"[agent] wrote {out_path} ({len(predictions)} cases)")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent-root", required=True,
                        help="path to the Project 1 job-agent folder")
    parser.add_argument("--backend", default="keyword",
                        choices=["auto", "engine", "keyword"])
    parser.add_argument("--golden", default="data/golden_cases.json")
    parser.add_argument("--postings", default="data/postings.csv")
    parser.add_argument("--out", default="predictions/agent_live.json")
    args = parser.parse_args()
    collect(Path(args.agent_root), args.backend, Path(args.golden),
            Path(args.postings), Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
