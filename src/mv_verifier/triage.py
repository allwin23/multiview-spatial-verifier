"""Active-learning triage: split verified annotations into auto-approved dataset and review_queue.jsonl."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from .schemas import ReviewItem, SceneFrame, VerifiedAnnotation


def assign_review_priority(ann: VerifiedAnnotation) -> str:
    """Assign human-review priority based on severity of disputes."""
    reasons = " ".join(ann.dispute_reasons)
    if "label_conflict" in reasons or "depth_outlier" in reasons:
        return "high"
    if "cross_view_3d_mismatch" in reasons or "vlm_disagreement" in reasons:
        return "medium"
    return "low"


def write_triage_outputs(
    output_dir: str | Path,
    annotations: Iterable[VerifiedAnnotation],
    frame_lookup: Dict[Tuple[str, str], SceneFrame],
) -> Dict[str, object]:
    """Write `auto_approved.jsonl`, `review_queue.jsonl`, and `triage_summary.json`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    auto_approved: List[Dict] = []
    review_items: List[ReviewItem] = []
    dispute_counts: Counter[str] = Counter()

    for ann in annotations:
        if ann.status == "auto_approved":
            frame = frame_lookup.get((ann.scene_id, ann.view_id))
            record = ann.to_dict()
            if frame is not None:
                record["image_path"] = frame.image_path
                record["image_width"] = frame.calibration.image_width
                record["image_height"] = frame.calibration.image_height
            auto_approved.append(record)
        else:
            for r in ann.dispute_reasons:
                dispute_counts[r.split(":")[0].split("(")[0]] += 1
            frame = frame_lookup.get((ann.scene_id, ann.view_id))
            img_path = frame.image_path if frame else ""
            review_items.append(
                ReviewItem(
                    scene_id=ann.scene_id,
                    view_id=ann.view_id,
                    image_path=img_path,
                    annotation=ann,
                    priority=assign_review_priority(ann),
                )
            )

    auto_path = out / "auto_approved.jsonl"
    with auto_path.open("w", encoding="utf-8") as f:
        for rec in auto_approved:
            f.write(json.dumps(rec) + "\n")

    queue_path = out / "review_queue.jsonl"
    with queue_path.open("w", encoding="utf-8") as f:
        for item in review_items:
            f.write(json.dumps(item.to_dict()) + "\n")

    total = len(auto_approved) + len(review_items)
    summary = {
        "total_annotations": total,
        "auto_approved_count": len(auto_approved),
        "review_required_count": len(review_items),
        "auto_accept_rate": round(len(auto_approved) / total, 4) if total else 0.0,
        "disagreement_rate": round(len(review_items) / total, 4) if total else 0.0,
        "dispute_breakdown": dict(dispute_counts),
        "artifacts": {
            "auto_approved": str(auto_path),
            "review_queue": str(queue_path),
        },
    }
    (out / "triage_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
