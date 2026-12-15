"""Render the scorecard as Markdown and as a single-page HTML report."""
from __future__ import annotations

import html
import json
from pathlib import Path

from .schemas import EvalResult, Scorecard, ScorecardRow


def _is_count(metric: str) -> bool:
    return metric.strip().lower() in {"cases evaluated", "dealbreaker cases"}


def _fmt(value: float | int | str, metric: str) -> str:
    if isinstance(value, str):
        return value
    if _is_count(metric):
        return str(int(value))
    if metric.startswith("Rubric"):
        return f"{float(value):.2f}"
    if "latency" in metric or "violations" in metric:
        if isinstance(value, int):
            return str(value)
        return f"{float(value):.1f}"
    if isinstance(value, int):
        return str(value)
    return f"{float(value) * 100:.1f}%"


def _delta(row: ScorecardRow) -> str:
    if isinstance(row.delta, str):
        return row.delta
    sign = "+" if row.delta >= 0 else ""
    if _is_count(row.metric):
        return f"{sign}{int(row.delta)}"
    if row.metric.startswith("Rubric"):
        return f"{sign}{row.delta:.2f}"
    if "latency" in row.metric or "violations" in row.metric:
        return f"{sign}{row.delta:.1f}"
    return f"{sign}{row.delta * 100:.1f} pp"


def render_markdown(card: Scorecard) -> str:
    lines = [
        "# Scorecard: current vs cheaper system",
        "",
        f"Generated: {card.generated_at}  ",
        f"Current: `{card.current_label}`  |  Cheaper: `{card.cheap_label}`",
        "",
        "## Current vs cheaper",
        "",
        "| Metric | Current | Cheaper | Delta |",
        "|---|---:|---:|---:|",
    ]
    for row in card.rows:
        lines.append(
            f"| {row.metric} | {_fmt(row.current, row.metric)} "
            f"| {_fmt(row.cheap, row.metric)} | {_delta(row)} |")
    if card.fix_rows:
        lines += ["", "## Failure fix: current vs fixed", "",
                  "| Metric | Current | Fixed | Delta |", "|---|---:|---:|---:|"]
        for row in card.fix_rows:
            lines.append(
                f"| {row.metric} | {_fmt(row.current, row.metric)} "
                f"| {_fmt(row.cheap, row.metric)} | {_delta(row)} |")
    lines += ["", "## Notes", ""]
    lines += [f"- {n}" for n in card.notes]
    return "\n".join(lines).rstrip() + "\n"


def render_html(card: Scorecard, meta: dict | None = None) -> str:
    meta = meta or {}
    title = "LLM Evaluation Scorecard"
    subtitle = (f"{html.escape(card.current_label)} vs "
                f"{html.escape(card.cheap_label)}")
    golden = meta.get("golden_summary", {})
    judge = meta.get("judge", "")

    def table(rows: list[ScorecardRow], headers: tuple[str, str, str]) -> str:
        body = []
        for row in rows:
            cls = "better" if (isinstance(row.delta, (int, float)) and row.delta > 0) else (
                "worse" if (isinstance(row.delta, (int, float)) and row.delta < 0) else "")
            body.append(
                "<tr>"
                f"<td class='metric'>{html.escape(row.metric)}</td>"
                f"<td class='num'>{html.escape(_fmt(row.current, row.metric))}</td>"
                f"<td class='num'>{html.escape(_fmt(row.cheap, row.metric))}</td>"
                f"<td class='num delta {cls}'>{html.escape(_delta(row))}</td>"
                "</tr>")
        return (f"<table><thead><tr><th>Metric</th><th>{headers[0]}</th>"
                f"<th>{headers[1]}</th><th>Delta</th></tr></thead>"
                f"<tbody>{''.join(body)}</tbody></table>")

    fix_html = ""
    if card.fix_rows:
        fix_html = (
            "<h2>Failure fix on dealbreaker cases</h2>"
            + table(card.fix_rows, ("Current", "Fixed")))

    notes_html = "".join(f"<li>{html.escape(n)}</li>" for n in card.notes)
    golden_line = ""
    if golden:
        golden_line = (
            f"<p class='meta'>Golden set: {golden.get('cases')} cases, "
            f"{golden.get('dealbreaker_cases')} with explicit dealbreakers, "
            f"{golden.get('no_match_cases')} no-match cases. "
            f"Judge: {html.escape(str(judge))}.</p>")

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title}</title>
<style>
  :root {{ --ink:#111827; --muted:#6b7280; --line:#e5e7eb; --accent:#0f766e; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; background:#f8fafc; color:var(--ink);
         font:15px/1.55 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto,
              Helvetica, Arial, sans-serif; }}
  main {{ max-width: 980px; margin:0 auto; padding:48px 24px 64px; }}
  h1 {{ font-size:30px; line-height:1.2; margin:0 0 6px; letter-spacing:-0.02em; }}
  h2 {{ font-size:19px; margin:36px 0 10px; }}
  .sub {{ color:var(--muted); margin:0 0 8px; }}
  .meta {{ color:var(--muted); font-size:13.5px; margin:0 0 22px; }}
  table {{ width:100%; border-collapse:collapse; background:#fff;
           border:1px solid var(--line); border-radius:8px; overflow:hidden; }}
  th {{ text-align:left; font-size:12px; text-transform:uppercase;
        letter-spacing:.06em; color:var(--muted); background:#f1f5f9;
        padding:10px 14px; border-bottom:1px solid var(--line); }}
  td {{ padding:9px 14px; border-bottom:1px solid var(--line); }}
  tr:last-child td {{ border-bottom:0; }}
  td.metric {{ font-weight:600; }}
  td.num, th:nth-child(n+2) {{ text-align:right; font-variant-numeric: tabular-nums; }}
  .delta.better {{ color:#047857; font-weight:600; }}
  .delta.worse {{ color:#b91c1c; font-weight:600; }}
  ul {{ padding-left:20px; color:var(--muted); font-size:13.5px; }}
  li {{ margin:4px 0; }}
  footer {{ margin-top:36px; color:var(--muted); font-size:12.5px;
            border-top:1px solid var(--line); padding-top:14px; }}
</style>
</head>
<body>
<main>
  <h1>{title}</h1>
  <p class="sub">{subtitle}</p>
  <p class="meta">Generated {html.escape(card.generated_at)}. {golden_line}</p>
  <h2>Current vs cheaper</h2>
  {table(card.rows, (html.escape(card.current_label), html.escape(card.cheap_label)))}
  {fix_html}
  <h2>Notes</h2>
  <ul>{notes_html}</ul>
  <footer>Job-Match Eval Kit v1.0 - Project 3 of the three-project portfolio.</footer>
</main>
</body>
</html>
"""


def save_eval(result: EvalResult, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return path


def load_eval(path: str | Path) -> EvalResult:
    return EvalResult.model_validate(json.loads(Path(path).read_text(encoding="utf-8")))


def write_scorecard(card: Scorecard, out_dir: str | Path,
                    meta: dict | None = None) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    md = out_dir / "scorecard.md"
    htm = out_dir / "scorecard.html"
    md.write_text(render_markdown(card), encoding="utf-8")
    htm.write_text(render_html(card, meta), encoding="utf-8")
    return md, htm
