"""3D evaluation metrics: Average Translation Error (ATE) and 3D Precision/Recall/F1."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from .geometry import euclidean_distance_3d
from .schemas import FusedObject3D, SceneFrame


def extract_unique_gt_3d_objects(
    frames: Sequence[SceneFrame],
    merge_dist_m: float = 0.75,
) -> List[Dict]:
    """Deduplicate multi-view GT 3D centroids into unique scene-level 3D ground-truth objects."""
    raw: List[Dict] = []
    for frame in frames:
        for gt in frame.ground_truth:
            if gt.center_3d is None:
                continue
            lbl = gt.label.lower()
            pt = gt.center_3d
            if any(r["label"] == lbl and euclidean_distance_3d(r["center_3d"], pt) < merge_dist_m for r in raw):
                continue
            raw.append({"label": lbl, "center_3d": pt})
    return raw


def evaluate_fused_3d(
    fused_by_scene: Dict[str, Sequence[FusedObject3D]],
    scenes: Dict[str, List[SceneFrame]],
    match_radius_m: float = 2.0,
) -> Dict[str, float]:
    """Evaluate scene-level fused 3D objects against deduplicated 3D GT centroids."""
    tp = 0
    fp = 0
    fn = 0
    translation_errors: List[float] = []

    for scene_id, frames in scenes.items():
        gt_objs = extract_unique_gt_3d_objects(frames)
        preds = sorted(fused_by_scene.get(scene_id, []), key=lambda o: o.confidence, reverse=True)
        matched_gt = [False] * len(gt_objs)

        for pred in preds:
            best_idx = -1
            best_dist = float("inf")
            for j, gt in enumerate(gt_objs):
                if matched_gt[j] or gt["label"] != pred.label.lower():
                    continue
                d = euclidean_distance_3d(pred.center_3d, gt["center_3d"])
                if d <= match_radius_m and d < best_dist:
                    best_dist = d
                    best_idx = j
            if best_idx >= 0:
                matched_gt[best_idx] = True
                tp += 1
                translation_errors.append(best_dist)
            else:
                fp += 1

        fn += sum(1 for m in matched_gt if not m)

    prec = tp / max(1, tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / max(1, tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    ate = (sum(translation_errors) / len(translation_errors)) if translation_errors else 0.0

    return {
        "precision_3d": round(prec, 4),
        "recall_3d": round(rec, 4),
        "f1_3d": round(f1, 4),
        "ate_m": round(ate, 4),
        "tp_3d": tp,
        "fp_3d": fp,
        "fn_3d": fn,
    }
