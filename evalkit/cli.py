"""Command-line interface.

  python -m evalkit.cli predict --system all --out-dir predictions
  python -m evalkit.cli evaluate --predictions predictions/agent_current.json \
      --judge offline --out artifacts/eval_current.json
  python -m evalkit.cli scorecard --current artifacts/eval_current.json \
      --cheap artifacts/eval_cheap.json --fixed artifacts/eval_fixed.json
  python -m evalkit.cli run --judge auto --out artifacts   # generate + all
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import settings
from .evaluate import context, load_prediction_file, run as run_eval
from .judges import build_judge
from .report import write_scorecard
from .scorecard import build_scorecard
from .systems import build_system, generate_predictions

SYSTEM_FILES = {
    "current": "agent_current.json",
    "cheap": "agent_cheap.json",
    "fixed": "agent_fixed.json",
}


def _predict(args: argparse.Namespace) -> int:
    cases, jobs, _ = context()
    names = list(SYSTEM_FILES) if args.system == "all" else [args.system]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in names:
        system = build_system(name)
        path = out_dir / SYSTEM_FILES[name]
        payload = generate_predictions(system, cases, path)
        print(f"[predict] {name:8s} -> {path} ({len(payload.cases)} cases)")
    return 0


def _evaluate(args: argparse.Namespace) -> int:
    cases, _, summary = context()
    result = run_eval(cases, args.predictions, judge_name=args.judge,
                      label=args.label)
    out = Path(args.out or (settings.artifacts_dir / "eval_current.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    print(json.dumps({
        "system": result.system, "judge": result.judge,
        "aggregate": result.aggregate, "golden": summary,
    }, indent=2))
    print(f"[evaluate] wrote {out}")
    return 0


def _scorecard(args: argparse.Namespace) -> int:
    from .report import load_eval
    current = load_eval(args.current)
    cheap = load_eval(args.cheap)
    fixed = load_eval(args.fixed) if args.fixed else None
    card = build_scorecard(current, cheap, fixed)
    out = Path(args.out or settings.artifacts_dir)
    _, jobs, summary = context()
    md, html = write_scorecard(card, out, {
        "golden_summary": summary,
        "judge": f"{current.judge} / {cheap.judge}",
    })
    print(f"[scorecard] {md}\n[scorecard] {html}")
    print(json.dumps({"current": current.system, "cheap": cheap.system,
                      "rows": [r.model_dump() for r in card.rows]}, indent=2))
    return 0


def _run(args: argparse.Namespace) -> int:
    cases, jobs, summary = context()
    out = Path(args.out or settings.artifacts_dir)
    pred_dir = Path(args.predictions_dir or settings.predictions_dir)
    out.mkdir(parents=True, exist_ok=True)
    pred_dir.mkdir(parents=True, exist_ok=True)

    judge = build_judge(args.judge)
    from .evaluate import evaluate_predictions
    results = {}
    for key, filename in SYSTEM_FILES.items():
        path = pred_dir / filename
        if args.generate or not path.exists():
            system = build_system(key)
            generate_predictions(system, cases, path)
            print(f"[run] generated {path}")
        result = evaluate_predictions(cases, load_prediction_file(path),
                                      judge, jobs, label=None)
        results[key] = result
        (out / f"eval_{key}.json").write_text(
            result.model_dump_json(indent=2), encoding="utf-8")
        print(f"[run] {key:7s} P@5={result.aggregate['p5']:.3f} "
              f"MRR={result.aggregate['mrr']:.3f} "
              f"compliance={result.aggregate['compliance']:.3f} "
              f"judge={result.judge}")

    card = build_scorecard(results["current"], results["cheap"], results["fixed"])
    md, html = write_scorecard(card, out, {
        "golden_summary": summary,
        "judge": f"{results['current'].judge}",
    })
    print(f"[run] scorecard: {md} and {html}")
    if args.gate:
        agg = results["current"].aggregate
        failures = []
        if agg["p5"] < args.min_p5:
            failures.append(f"P@5 {agg['p5']:.3f} < {args.min_p5}")
        if agg["compliance"] < args.min_compliance:
            failures.append(
                f"compliance {agg['compliance']:.3f} < {args.min_compliance}")
        if failures:
            print("[gate] FAIL: " + "; ".join(failures))
            return 2
        print("[gate] PASS")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="evalkit",
        description="LLM evaluation harness for the Job-Match Agent (Project 3)")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("predict", help="generate prediction files")
    p.add_argument("--system", default="all",
                   choices=["all", "current", "cheap", "fixed"])
    p.add_argument("--out-dir", default=str(settings.predictions_dir))
    p.set_defaults(func=_predict)

    p = sub.add_parser("evaluate", help="evaluate one prediction file")
    p.add_argument("--predictions", required=True)
    p.add_argument("--judge", default=None,
                   help="auto|offline|zai|openai (default: settings.judge)")
    p.add_argument("--label", default=None)
    p.add_argument("--out", default=None)
    p.set_defaults(func=_evaluate)

    p = sub.add_parser("scorecard", help="build the scorecard page")
    p.add_argument("--current", required=True)
    p.add_argument("--cheap", required=True)
    p.add_argument("--fixed", default=None)
    p.add_argument("--out", default=None)
    p.set_defaults(func=_scorecard)

    p = sub.add_parser("run", help="generate (optional) + evaluate + scorecard")
    p.add_argument("--judge", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--predictions-dir", default=None)
    p.add_argument("--generate", action="store_true",
                   help="regenerate predictions before evaluating")
    p.add_argument("--gate", action="store_true",
                   help="exit non-zero if the current system regresses")
    p.add_argument("--min-p5", type=float, default=0.50)
    p.add_argument("--min-compliance", type=float, default=0.80)
    p.set_defaults(func=_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
