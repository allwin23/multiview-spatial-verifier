"""Active-learning uncertainty sampling with scene-diversity budgeting."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List


def score_review_informativeness(item: Dict) -> float:
    """Rank review-queue items by epistemic uncertainty + 3D spatial disagreement."""
    ann = item.get("annotation", item)
    reasons = item.get("dispute_reasons", ann.get("dispute_reasons", []))
    consensus = float(ann.get("consensus_score", 0.5))
    prim = float(ann.get("primary_conf", 0.5))
    vlm = float(ann.get("vlm_conf", 0.5))

    uncertainty = 1.0 - consensus
    model_gap = abs(prim - vlm)
    reason_text = " ".join(reasons)
    spatial_bonus = 0.0
    if "label_conflict" in reason_text:
        spatial_bonus += 0.35
    if "cross_view_3d_mismatch" in reason_text:
        spatial_bonus += 0.25
    if "depth_outlier" in reason_text:
        spatial_bonus += 0.20
    if "missing_box_proposal" in reason_text:
        spatial_bonus += 0.15

    return round(0.45 * uncertainty + 0.25 * model_gap + spatial_bonus, 4)


def select_active_learning_batch(
    review_queue_jsonl: str | Path,
    budget: int = 20,
    max_per_scene: int = 3,
) -> List[Dict]:
    """Select top-`budget` highest-value review items while enforcing per-scene diversity."""
    p = Path(review_queue_jsonl)
    if not p.exists():
        return []

    items = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    scored = []
    for item in items:
        enriched = dict(item)
        enriched["al_score"] = score_review_informativeness(item)
        scored.append(enriched)

    scored.sort(key=lambda x: x["al_score"], reverse=True)
    selected: List[Dict] = []
    per_scene = Counter()

    for item in scored:
        if len(selected) >= budget:
            break
        sid = item.get("scene_id", "unknown")
        if per_scene[sid] >= max_per_scene:
            continue
        per_scene[sid] += 1
        selected.append(item)

    # Backfill if budget not filled due to diversity cap
    if len(selected) < budget:
        selected_ids = {id(x) for x in selected}
        for item in scored:
            if len(selected) >= budget:
                break
            if id(item) not in selected_ids:
                selected.append(item)

    return selected
