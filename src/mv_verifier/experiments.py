"""Lightweight JSONL experiment tracking and run-to-run metric comparator."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional


def _current_git_sha() -> str:
    try:
        out = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL)
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def log_experiment(
    log_file: str | Path,
    run_name: str,
    config: Dict[str, Any],
    metrics: Dict[str, Any],
) -> Dict[str, Any]:
    """Append an experiment record to JSONL with git SHA and UTC timestamp."""
    entry = {
        "run_name": run_name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "git_sha": _current_git_sha(),
        "config": config,
        "metrics": metrics,
    }
    p = Path(log_file)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def load_experiments(log_file: str | Path) -> List[Dict[str, Any]]:
    p = Path(log_file)
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def compare_experiments(run_a: Dict[str, Any], run_b: Dict[str, Any]) -> Dict[str, float]:
    """Compute metric deltas (`run_b - run_a`) across numeric top-level metric keys."""
    ma = run_a.get("metrics", {})
    mb = run_b.get("metrics", {})
    deltas: Dict[str, float] = {}
    for k in sorted(set(ma.keys()) & set(mb.keys())):
        if isinstance(ma[k], (int, float)) and isinstance(mb[k], (int, float)):
            deltas[f"delta_{k}"] = round(float(mb[k]) - float(ma[k]), 4)
    return deltas
