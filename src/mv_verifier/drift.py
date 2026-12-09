"""Dataset distribution profiling and Population Stability Index (PSI) drift detection."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List


def compute_dataset_profile(records: Iterable[Dict] | str | Path) -> Dict[str, object]:
    """Summarize class frequencies, depth histogram, and mean consensus score."""
    if isinstance(records, (str, Path)):
        p = Path(records)
        items = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        items = list(records)

    cls_counts = Counter()
    depth_bins = Counter({"0_10": 0, "10_20": 0, "20_35": 0, "35_plus": 0})
    scores: List[float] = []

    for rec in items:
        cls_counts[str(rec.get("label", "unknown")).lower()] += 1
        d = float(rec.get("depth_m", 10.0))
        if d < 10.0:
            depth_bins["0_10"] += 1
        elif d < 20.0:
            depth_bins["10_20"] += 1
        elif d < 35.0:
            depth_bins["20_35"] += 1
        else:
            depth_bins["35_plus"] += 1
        if "consensus_score" in rec:
            scores.append(float(rec["consensus_score"]))

    n = max(1, len(items))
    return {
        "total": len(items),
        "class_probs": {k: round(v / n, 4) for k, v in sorted(cls_counts.items())},
        "depth_probs": {k: round(v / n, 4) for k, v in depth_bins.items()},
        "mean_consensus_score": round(sum(scores) / len(scores), 4) if scores else 0.0,
    }


def _compute_psi(ref_probs: Dict[str, float], cur_probs: Dict[str, float], eps: float = 1e-4) -> float:
    keys = set(ref_probs.keys()) | set(cur_probs.keys())
    psi = 0.0
    for k in keys:
        p = max(eps, float(ref_probs.get(k, 0.0)))
        q = max(eps, float(cur_probs.get(k, 0.0)))
        psi += (q - p) * math.log(q / p)
    return round(psi, 4)


def detect_drift(
    reference_profile: Dict[str, object],
    current_profile: Dict[str, object],
    psi_threshold: float = 0.25,
) -> Dict[str, object]:
    """Compare class & depth distributions against reference split using PSI."""
    class_psi = _compute_psi(reference_profile.get("class_probs", {}), current_profile.get("class_probs", {}))
    depth_psi = _compute_psi(reference_profile.get("depth_probs", {}), current_profile.get("depth_probs", {}))
    alerts: List[str] = []
    if class_psi >= psi_threshold:
        alerts.append(f"class_distribution_drift(PSI={class_psi})")
    if depth_psi >= psi_threshold:
        alerts.append(f"depth_distribution_drift(PSI={depth_psi})")

    return {
        "class_psi": class_psi,
        "depth_psi": depth_psi,
        "drift_detected": len(alerts) > 0,
        "alerts": alerts,
    }
