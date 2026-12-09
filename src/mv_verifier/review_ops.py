"""Human-in-the-loop review resolution, hard-negative extraction, and SHA256 dataset audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def apply_review_decisions(
    review_queue_jsonl: str | Path,
    decisions: Iterable[Dict],
    output_dir: str | Path,
    auto_approved_jsonl: Optional[str | Path] = None,
) -> Dict[str, object]:
    """Apply human decisions (`approve`, `relabel`, `adjust_box`, `reject`) to review queue items.

    Each decision dict expects:
      - `annotation_id`: str (or `index`: int fallback)
      - `action`: `"approve" | "relabel" | "adjust_box" | "reject"`
      - optional `new_label`: str
      - optional `new_box`: `[x1, y1, x2, y2]`
      - optional `reviewer`: str

    Writes:
      - `verified_merged.jsonl`
      - `hard_negatives.jsonl` (rejected boxes for negative mining)
      - `review_queue_remaining.jsonl`
      - `dataset_audit.json` (counts + SHA256 hashes)
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    q_path = Path(review_queue_jsonl)
    queue_items = (
        [json.loads(line) for line in q_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if q_path.exists()
        else []
    )

    decision_by_id: Dict[str, Dict] = {}
    for d in decisions:
        key = str(d.get("annotation_id") or "")
        if key:
            decision_by_id[key] = d

    merged: List[Dict] = []
    if auto_approved_jsonl and Path(auto_approved_jsonl).exists():
        for line in Path(auto_approved_jsonl).read_text(encoding="utf-8").splitlines():
            if line.strip():
                merged.append(json.loads(line))

    hard_negatives: List[Dict] = []
    remaining: List[Dict] = []
    counts = {"approved": 0, "relabeled": 0, "adjusted": 0, "rejected": 0, "pending": 0}

    for item in queue_items:
        ann = dict(item.get("annotation", {}))
        ann_id = str(ann.get("annotation_id") or "")
        dec = decision_by_id.get(ann_id)
        if dec is None:
            remaining.append(item)
            counts["pending"] += 1
            continue

        action = str(dec.get("action", "")).lower()
        reviewer = dec.get("reviewer", "human_reviewer")
        if action == "reject":
            hard_negatives.append(
                {
                    "scene_id": item.get("scene_id"),
                    "view_id": item.get("view_id"),
                    "image_path": item.get("image_path"),
                    "rejected_label": ann.get("label"),
                    "box": [ann.get("x1"), ann.get("y1"), ann.get("x2"), ann.get("y2")],
                    "dispute_reasons": ann.get("dispute_reasons", []),
                    "reviewer": reviewer,
                }
            )
            counts["rejected"] += 1
        elif action in ("approve", "relabel", "adjust_box"):
            if action == "relabel" and dec.get("new_label"):
                ann["label"] = str(dec["new_label"]).lower()
                counts["relabeled"] += 1
            elif action == "adjust_box" and dec.get("new_box"):
                bx = dec["new_box"]
                ann["x1"], ann["y1"], ann["x2"], ann["y2"] = float(bx[0]), float(bx[1]), float(bx[2]), float(bx[3])
                if dec.get("new_label"):
                    ann["label"] = str(dec["new_label"]).lower()
                counts["adjusted"] += 1
            else:
                counts["approved"] += 1
            ann["status"] = "human_verified"
            ann["reviewer"] = reviewer
            ann["image_path"] = item.get("image_path", ann.get("image_path", ""))
            merged.append(ann)
        else:
            remaining.append(item)
            counts["pending"] += 1

    merged_path = out / "verified_merged.jsonl"
    merged_path.write_text("\n".join(json.dumps(r) for r in merged) + ("\n" if merged else ""), encoding="utf-8")

    neg_path = out / "hard_negatives.jsonl"
    neg_path.write_text(
        "\n".join(json.dumps(r) for r in hard_negatives) + ("\n" if hard_negatives else ""), encoding="utf-8"
    )

    rem_path = out / "review_queue_remaining.jsonl"
    rem_path.write_text("\n".join(json.dumps(r) for r in remaining) + ("\n" if remaining else ""), encoding="utf-8")

    audit = {
        "counts": counts,
        "merged_total": len(merged),
        "hard_negatives_total": len(hard_negatives),
        "remaining_total": len(remaining),
        "checksums_sha256": {
            "verified_merged.jsonl": _sha256_file(merged_path),
            "hard_negatives.jsonl": _sha256_file(neg_path),
            "review_queue_remaining.jsonl": _sha256_file(rem_path),
        },
    }
    (out / "dataset_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return audit
