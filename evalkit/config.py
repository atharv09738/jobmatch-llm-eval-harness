"""Central configuration, loaded from environment variables with sane defaults.

Every path is resolved relative to the repository root so the harness runs
from any working directory, in CI and on a laptop.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _env(key: str, default: str = "") -> str:
    return os.environ.get(key, default)


@dataclass(frozen=True)
class Settings:
    root: Path = field(default_factory=lambda: ROOT)
    data_dir: Path = field(default_factory=lambda: Path(
        _env("EVAL_DATA_DIR", str(ROOT / "data"))))
    predictions_dir: Path = field(default_factory=lambda: Path(
        _env("EVAL_PREDICTIONS_DIR", str(ROOT / "predictions"))))
    artifacts_dir: Path = field(default_factory=lambda: Path(
        _env("EVAL_ARTIFACTS_DIR", str(ROOT / "artifacts"))))

    # --- evaluation ---
    top_k: int = field(default_factory=lambda: int(_env("EVAL_TOP_K", "5")))

    # --- judge ---
    # auto | offline | zai | openai
    judge: str = field(default_factory=lambda: _env("EVAL_JUDGE", "auto"))
    judge_model: str = field(default_factory=lambda: _env(
        "EVAL_JUDGE_MODEL", "glm-4-plus"))
    openai_model: str = field(default_factory=lambda: _env(
        "OPENAI_MODEL", "gpt-4o-mini"))
    openai_base_url: str = field(default_factory=lambda: _env("OPENAI_BASE_URL", ""))
    openai_api_key: str = field(default_factory=lambda: _env("OPENAI_API_KEY", ""))
    zai_bin: str = field(default_factory=lambda: _env("ZAI_BIN", "z-ai"))
    zai_timeout: int = field(default_factory=lambda: int(_env("ZAI_TIMEOUT", "120")))
    judge_retries: int = field(default_factory=lambda: int(
        _env("EVAL_JUDGE_RETRIES", "3")))
    judge_delay: float = field(default_factory=lambda: float(
        _env("EVAL_JUDGE_DELAY", "0.3")))
    cache: bool = field(default_factory=lambda: _env(
        "EVAL_JUDGE_CACHE", "1") == "1")

    @property
    def golden_path(self) -> Path:
        return self.data_dir / "golden_cases.json"

    @property
    def postings_path(self) -> Path:
        return self.data_dir / "postings.csv"

    @property
    def cache_path(self) -> Path:
        return self.artifacts_dir / "judge_cache.json"

    def ensure_dirs(self) -> None:
        for p in (self.data_dir, self.predictions_dir, self.artifacts_dir):
            p.mkdir(parents=True, exist_ok=True)


settings = Settings()
