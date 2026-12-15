"""Pytest bootstrap: make the repo root importable regardless of how pytest runs.

CI invokes bare `pytest -q`, which does NOT add the repository root to
sys.path (unlike `python -m pytest`), so `import evalkit` fails during
collection. Inserting the root here fixes every invocation style.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
