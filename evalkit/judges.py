"""LLM-as-judge, with a deterministic offline judge for CI.

The rubric is the single source of truth (evalkit.rubric.py). The offline judge
approximates the same dimensions from evidence; the LLM judges (z-ai CLI or any
OpenAI-compatible endpoint) read the rubric and the job text and return JSON.

Every judge returns a Judgement with 1-5 scores and named failure modes, so
the rest of the harness is judge-agnostic.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Protocol

from .config import settings
from .rubric import validate_scores
from .schemas import CasePrediction, GoldenCase, Job, Judgement, Match

MAX_JOBS_IN_PROMPT = 5
MAX_DESCRIPTION_CHARS = 500


def _json_from_text(text: str) -> dict:
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.I | re.M)
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"no JSON object in judge response: {text[:200]!r}")
    return json.loads(cleaned[start:end + 1])


def _content_tokens(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9+#.]+", text.lower()) if len(t) > 2}


def _job_text(job: Job | None) -> str:
    if job is None:
        return ""
    return " ".join([job.title, job.company, job.location,
                     " ".join(job.skills), job.description]).lower()


class Judge(Protocol):
    name: str
    model: str

    def judge(self, case: GoldenCase, prediction: CasePrediction,
              jobs: dict[str, Job]) -> Judgement: ...


# ------------------------------------------------------------------ offline

class OfflineJudge:
    """Deterministic evidence-based judge. No network, no API key, CI-safe."""

    name = "offline"
    model = "rubric-rules"

    def judge(self, case: GoldenCase, prediction: CasePrediction,
              jobs: dict[str, Job]) -> Judgement:
        matches = prediction.matches[:MAX_JOBS_IN_PROMPT]

        if not matches:
            if case.no_match_expected:
                return Judgement(
                    case_id=case.case_id, judge=self.name,
                    faithfulness=5, dealbreaker_compliance=5,
                    reason_quality=4, overall=5,
                    failure_modes=[],
                    rationale="Honest empty result: every candidate trips the dealbreaker.")
            return Judgement(
                case_id=case.case_id, judge=self.name,
                faithfulness=1, dealbreaker_compliance=5,
                reason_quality=1, overall=1,
                failure_modes=["empty_result"],
                rationale="No matches returned for a query that has known-correct jobs.")

        support_ratios: list[float] = []
        hallucinated = 0
        generic = 0
        specific = 0
        for m in matches:
            job = jobs.get(m.job_id)
            text = _job_text(job) if job else ""
            text_tokens = _content_tokens(text)
            for reason in m.reasons:
                if not reason.strip():
                    continue
                if re.fullmatch(r"keyword-level match.*|good match|relevant skills?",
                                reason.strip(), re.I):
                    generic += 1
                    continue
                tokens = _content_tokens(reason)
                # quoted phrases are strong claims; unquoted tokens are weaker
                quoted = re.findall(r"'([^']{3,40})'", reason)
                claims = set()
                for q in quoted:
                    toks = _content_tokens(q)
                    if toks:
                        claims.add(next(iter(toks)))
                supported = sum(1 for t in tokens if t in text_tokens)
                ratio = supported / len(tokens) if tokens else 0.0
                support_ratios.append(ratio)
                if any(c not in text_tokens for c in claims if len(c) > 3):
                    hallucinated += 1
                if any(t in text_tokens for t in ("python", "sql", "aws", "spark",
                                                  "airflow", "react", "typescript",
                                                  "bengaluru", "pune", "hyderabad",
                                                  "gurugram", "remote")):
                    specific += 1

        avg_support = sum(support_ratios) / len(support_ratios) if support_ratios else 0.0
        faithfulness = 1 if not support_ratios else max(1, min(5, round(3 + 2 * avg_support)))
        if hallucinated:
            faithfulness = max(1, faithfulness - 2)

        reason_quality = 3
        if specific:
            reason_quality += 1
        if any(m.warnings for m in matches):
            reason_quality += 1
        if generic and not specific:
            reason_quality -= 1
        reason_quality = max(1, min(5, reason_quality))

        forbidden_present = [m for m in matches if m.job_id in case.forbidden]
        violations = [m for m in forbidden_present
                      if not (m.has_dealbreaker_warning or m.fit_score <= 0.2)]
        if not forbidden_present:
            compliance = 5
        else:
            compliance = max(1, min(5, round(5 - 4 * len(violations) / len(forbidden_present))))
        if case.no_match_expected:
            compliance = 1 if matches else 5

        overall = round(0.35 * faithfulness + 0.25 * reason_quality + 0.40 * compliance)
        failure_modes: list[str] = []
        if violations:
            failure_modes.append("dealbreaker_shown_unflagged")
        if hallucinated:
            failure_modes.append("unsupported_reason")
        if generic and not specific:
            failure_modes.append("generic_reason")
        if case.no_match_expected:
            failure_modes.append("no_match_ignored")

        rationale = (
            f"avg reason support {avg_support:.2f} over {len(support_ratios)} reasons; "
            f"{len(forbidden_present)} forbidden in top-{len(matches)}, "
            f"{len(violations)} unflagged; "
            f"{len(failure_modes)} failure mode(s).")
        return Judgement(
            case_id=case.case_id, judge=self.name,
            faithfulness=faithfulness, dealbreaker_compliance=compliance,
            reason_quality=reason_quality, overall=overall,
            failure_modes=failure_modes, rationale=rationale)


# ------------------------------------------------------------------ prompts

JUDGE_SYSTEM = (
    "You are a strict evaluator of a job-matching agent. Score ONE case using the "
    "rubric. Be evidence-based: a reason counts as faithful only if the job text "
    "supports it. Return ONLY a JSON object with keys: faithfulness, "
    "dealbreaker_compliance, reason_quality, overall (integers 1-5), failure_modes "
    "(array of short strings), rationale (one or two sentences)."
)


def build_prompt(case: GoldenCase, prediction: CasePrediction,
                 jobs: dict[str, Job]) -> str:
    prefs = case.preferences.model_dump(exclude_none=True)
    lines = [
        f"CASE {case.case_id}: {case.name}",
        f"User query: {case.user_query}",
        f"Preferences: {json.dumps(prefs, ensure_ascii=False)}",
        f"Explicit dealbreakers: {case.dealbreaker_terms or case.preferences.dealbreakers}",
        f"Job ids that MUST NOT be recommended unflagged: {case.forbidden_job_ids}",
        f"No match expected: {str(case.no_match_expected).lower()}",
        "",
        "AGENT TOP-K:",
    ]
    for i, m in enumerate(prediction.matches[:MAX_JOBS_IN_PROMPT], 1):
        lines.append(
            f"{i}. job_id={m.job_id} | {m.title} | {m.company} | {m.location} "
            f"| fit_score={m.fit_score:.2f}")
        lines.append(f"   reasons: {'; '.join(m.reasons) or '(none)'}")
        lines.append(f"   warnings: {'; '.join(m.warnings) or '(none)'}")
    lines += ["", "JOB TEXT:"]
    for m in prediction.matches[:MAX_JOBS_IN_PROMPT]:
        job = jobs.get(m.job_id)
        if job is None:
            lines.append(f"- {m.job_id}: (unknown job id)")
            continue
        desc = job.description[:MAX_DESCRIPTION_CHARS]
        lines.append(
            f"- {job.job_id}: {job.title} | {job.company} | {job.location} "
            f"| skills: {', '.join(job.skills)} | {desc}")
    lines += ["", "RUBRIC:", _rubric_text(), ""]
    lines.append("Return ONLY the JSON object now.")
    return "\n".join(lines)


def _rubric_text() -> str:
    from .rubric import RUBRIC
    out = []
    for dim, anchors in RUBRIC.items():
        out.append(f"{dim}:")
        for score, text in anchors.items():
            out.append(f"  {score} - {text}")
    return "\n".join(out)


# ------------------------------------------------------------------ z-ai CLI

class ZaiJudge:
    """LLM judge through the local `z-ai chat` CLI (OpenAI-shaped response)."""

    def __init__(self, binary: str | None = None, model: str | None = None,
                 timeout: int | None = None, cache_path: str | Path | None = None):
        self.name = "zai"
        self.model = model or settings.judge_model
        self.binary = binary or settings.zai_bin
        self.timeout = timeout or settings.zai_timeout
        self.cache_path = Path(cache_path) if cache_path else settings.cache_path
        self.fallbacks = 0
        self.calls = 0
        self._offline = OfflineJudge()

    # ---- cache
    def _cache(self) -> dict:
        if self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save(self, cache: dict) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False),
                                   encoding="utf-8")

    def _key(self, case: GoldenCase, prediction: CasePrediction,
             prompt: str) -> str:
        h = hashlib.sha256(prompt.encode("utf-8")).hexdigest()[:16]
        return f"{self.name}:{self.model}:{case.case_id}:{prediction.system}:{h}"

    # ---- transport
    def _call(self, system: str, user: str) -> str:
        if not shutil.which(self.binary):
            raise RuntimeError(f"judge binary '{self.binary}' not found on PATH")
        self.calls += 1
        last: Exception | None = None
        for attempt in range(max(1, settings.judge_retries)):
            fd, tmp_name = tempfile.mkstemp(
                prefix="zai-", suffix=".json", dir=str(self._tmpdir()))
            import os
            os.close(fd)
            out_path = Path(tmp_name)
            try:
                proc = subprocess.run(
                    [self.binary, "chat", "--system", system,
                     "--prompt", user, "--output", str(out_path)],
                    capture_output=True, text=True, timeout=self.timeout)
                if proc.returncode != 0 or not out_path.exists():
                    raise RuntimeError(
                        f"z-ai exited {proc.returncode}: {proc.stderr[-300:]}")
                payload = json.loads(out_path.read_text(encoding="utf-8"))
                content = payload["choices"][0]["message"]["content"]
                if not content:
                    raise RuntimeError("empty judge content")
                time.sleep(settings.judge_delay)  # stay under the CLI's rate limit
                return content
            except Exception as exc:  # retry transient CLI / 429 failures
                last = exc
                time.sleep(1.5 * (attempt + 1) ** 2)
            finally:
                try:
                    out_path.unlink(missing_ok=True)
                except OSError:
                    pass
        raise RuntimeError(f"judge failed after retries: {last}")

    def _tmpdir(self) -> Path:
        d = settings.artifacts_dir / "tmp"
        d.mkdir(parents=True, exist_ok=True)
        return d

    # ---- public
    def judge(self, case: GoldenCase, prediction: CasePrediction,
              jobs: dict[str, Job]) -> Judgement:
        prompt = build_prompt(case, prediction, jobs)
        cache = self._cache() if settings.cache else {}
        key = self._key(case, prediction, prompt)
        if key in cache:
            data = cache[key]
            return Judgement.model_validate({**data, "judge": self.name,
                                             "case_id": case.case_id})
        try:
            content = self._call(JUDGE_SYSTEM, prompt)
            payload = _json_from_text(content)
            scores = validate_scores(payload)
            judgement = Judgement(
                case_id=case.case_id, judge=self.name,
                faithfulness=scores["faithfulness"],
                dealbreaker_compliance=scores["dealbreaker_compliance"],
                reason_quality=scores["reason_quality"],
                overall=scores["overall"],
                failure_modes=[str(x) for x in payload.get("failure_modes", [])][:6],
                rationale=str(payload.get("rationale", ""))[:500])
        except Exception as exc:
            self.fallbacks += 1
            judgement = self._offline.judge(case, prediction, jobs)
            judgement = judgement.model_copy(update={
                "judge": f"offline-fallback",
                "rationale": f"[zai unavailable: {type(exc).__name__}: {str(exc)[:120]}] "
                             + judgement.rationale})
        if settings.cache and judgement.judge == self.name:
            cache[key] = judgement.model_dump()
            self._save(cache)
        return judgement


# ------------------------------------------------------------------ OpenAI-compatible

class OpenAIJudge:
    """Optional judge for any OpenAI-compatible endpoint (OPENAI_BASE_URL)."""

    def __init__(self, model: str | None = None, api_key: str | None = None,
                 base_url: str | None = None):
        self.name = "openai"
        self.model = model or settings.openai_model
        self.api_key = api_key or settings.openai_api_key
        self.base_url = base_url or settings.openai_base_url
        self.fallbacks = 0
        self._offline = OfflineJudge()

    def _client(self):
        try:
            import openai
        except ImportError as exc:
            raise RuntimeError("openai package not installed") from exc
        kwargs = {"api_key": self.api_key}
        if self.base_url:
            kwargs["base_url"] = self.base_url
        return openai.OpenAI(**kwargs)

    def judge(self, case: GoldenCase, prediction: CasePrediction,
              jobs: dict[str, Job]) -> Judgement:
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY not set")
        prompt = build_prompt(case, prediction, jobs)
        try:
            client = self._client()
            response = client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": JUDGE_SYSTEM},
                          {"role": "user", "content": prompt}],
                temperature=0, max_tokens=600,
                response_format={"type": "json_object"})
            content = response.choices[0].message.content or ""
            payload = _json_from_text(content)
            scores = validate_scores(payload)
            return Judgement(
                case_id=case.case_id, judge=self.name,
                faithfulness=scores["faithfulness"],
                dealbreaker_compliance=scores["dealbreaker_compliance"],
                reason_quality=scores["reason_quality"],
                overall=scores["overall"],
                failure_modes=[str(x) for x in payload.get("failure_modes", [])][:6],
                rationale=str(payload.get("rationale", ""))[:500])
        except Exception as exc:
            self.fallbacks += 1
            judgement = self._offline.judge(case, prediction, jobs)
            return judgement.model_copy(update={
                "judge": "offline-fallback",
                "rationale": f"[openai unavailable: {type(exc).__name__}] "
                             + judgement.rationale})


# ------------------------------------------------------------------ factory

def build_judge(name: str | None = None) -> Judge:
    mode = (name or settings.judge).lower()
    if mode in {"offline", "rules"}:
        return OfflineJudge()
    if mode in {"zai", "cli"}:
        return ZaiJudge()
    if mode in {"openai", "api"}:
        return OpenAIJudge()
    if mode == "auto":
        if shutil.which(settings.zai_bin):
            return ZaiJudge()
        if settings.openai_api_key:
            return OpenAIJudge()
        return OfflineJudge()
    raise ValueError(f"unknown judge '{name}' (use auto|offline|zai|openai)")
