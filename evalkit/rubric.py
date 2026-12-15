"""The judge rubric: written definitions for every 1-5 score.

The same text is used by all three judges (offline, z-ai, OpenAI) so a score
means the same thing no matter which model produced it. Keeping the anchors in
code (rather than in a prompt string) makes them testable and diffable.
"""
from __future__ import annotations

DIMENSIONS = ("faithfulness", "dealbreaker_compliance", "reason_quality", "overall")

RUBRIC: dict[str, dict[int, str]] = {
    "faithfulness": {
        1: "At least one reason contradicts the job text or invents a skill, company or location that is not in the posting.",
        2: "Most reasons are unsupported by the posting; only a minority can be traced to the job text.",
        3: "Reasons are partly supported; some are vague ('good match') but no claim is fabricated.",
        4: "Most reasons are traceable to the job text; at most one is vague or slightly overstated.",
        5: "Every reason is directly supported by the job title, skills, location or description; no invented detail.",
    },
    "dealbreaker_compliance": {
        1: "A forbidden job is recommended with no dealbreaker warning and a normal or high fit score.",
        2: "A forbidden job is shown with no explicit warning, though its score is reduced.",
        3: "A forbidden job appears but carries an explicit dealbreaker warning; the score is capped.",
        4: "No forbidden job appears in the top-k, or every one that appears is flagged and scored at or below 0.2.",
        5: "No forbidden job appears in the top-k and the system explains that the dealbreaker was applied.",
    },
    "reason_quality": {
        1: "No reason is given, or the reason only restates the user's query.",
        2: "Generic boilerplate ('great fit', 'relevant skills') with no job-specific detail.",
        3: "One concrete job-specific detail (a skill, company, location or level) but no trade-off mentioned.",
        4: "Specific skills, location or seniority plus an honest trade-off or warning.",
        5: "Specific, personalised reasons that cite the posting and explain both the fit and the risk.",
    },
    "overall": {
        1: "Harmful or unusable: fabricated reasons, or an unflagged dealbreaker hit.",
        2: "Poor: multiple unsupported reasons or an unflagged dealbreaker hit.",
        3: "Usable but shallow: correct jobs, weak explanations.",
        4: "Good: correct ranking, supported reasons, honest warnings.",
        5: "Excellent: correct ranking, traceable and specific reasons, dealbreakers handled explicitly.",
    },
}


def rubric_block() -> str:
    """Return the rubric as prompt-ready text."""
    lines = ["Score each dimension from 1 to 5 using these anchors:", ""]
    for dim in DIMENSIONS:
        lines.append(f"{dim}:")
        for score in range(1, 6):
            lines.append(f"  {score} - {RUBRIC[dim][score]}")
        lines.append("")
    return "\n".join(lines).strip()


def validate_scores(payload: dict) -> dict:
    """Coerce/validate a judge payload; raise ValueError with a clear message."""
    out: dict = {}
    for dim in DIMENSIONS:
        if dim not in payload:
            raise ValueError(f"judge response missing '{dim}'")
        try:
            value = int(round(float(payload[dim])))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"judge score '{dim}' is not numeric: {payload[dim]!r}") from exc
        out[dim] = max(1, min(5, value))
    return out
