"""End-to-end smoke test: generate predictions, evaluate offline, build scorecard."""
from __future__ import annotations

import json
from pathlib import Path

from evalkit.evaluate import evaluate_predictions
from evalkit.golden import load_golden, load_jobs
from evalkit.judges import OfflineJudge
from evalkit.scorecard import build_scorecard
from evalkit.systems import build_system, generate_predictions

ROOT = Path(__file__).resolve().parent.parent


def test_offline_end_to_end(tmp_path: Path) -> None:
    cases = load_golden(ROOT / "data" / "golden_cases.json",
                        load_jobs(ROOT / "data" / "postings.csv"))
    jobs = load_jobs(ROOT / "data" / "postings.csv")
    judge = OfflineJudge()
    results = {}
    for name, filename in (("current", "agent_current.json"),
                           ("cheap", "agent_cheap.json"),
                           ("fixed", "agent_fixed.json")):
        path = tmp_path / filename
        payload = generate_predictions(build_system(name), cases, path)
        assert path.exists()
        raw = json.loads(path.read_text(encoding="utf-8"))
        assert raw["system"] == payload.system
        results[name] = evaluate_predictions(cases, payload, judge, jobs)

    assert results["fixed"].aggregate["compliance"] == 1.0
    assert results["fixed"].aggregate["violations"] == 0.0
    assert results["current"].aggregate["violations"] > 0
    assert results["cheap"].aggregate["violations"] > results["current"].aggregate["violations"]

    card = build_scorecard(results["current"], results["cheap"],
                           results["fixed"])
    assert any(r.metric == "Dealbreaker compliance" for r in card.rows)
