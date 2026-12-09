"""Fine-grained error analysis sliced by class, camera view, and 3D depth bucket."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

from .metrics import evaluate_detections


def _depth_bucket(center_3d: Tuple[float, float, float] | List[float] | None) -> str:
    if not center_3d:
        return "unknown"
    dist = float(center_3d[2])
    if dist < 10.0:
        return "near_0_10m"
    if dist < 20.0:
        return "mid_10_20m"
    return "far_20m_plus"


def analyze_errors_sliced(
    predictions_by_img: Dict[Tuple[str, str], List[Dict]],
    ground_truth_by_img: Dict[Tuple[str, str], List[Dict]],
    iou_threshold: float = 0.50,
    conf_threshold: float = 0.30,
) -> Dict[str, Dict[str, Dict[str, float]]]:
    """Slice precision/recall/F1/mAP@0.5 by camera `view_id` and `class` + GT depth buckets."""
    # 1. Slice by camera view_id
    views = sorted({vid for (_, vid) in set(predictions_by_img.keys()) | set(ground_truth_by_img.keys())})
    by_view: Dict[str, Dict[str, float]] = {}
    for vid in views:
        p_sub = {k: v for k, v in predictions_by_img.items() if k[1] == vid}
        g_sub = {k: v for k, v in ground_truth_by_img.items() if k[1] == vid}
        by_view[vid] = evaluate_detections(p_sub, g_sub, iou_threshold=iou_threshold, conf_threshold=conf_threshold)

    # 2. Slice by class
    classes = sorted({str(g["label"]).lower() for gl in ground_truth_by_img.values() for g in gl})
    by_class: Dict[str, Dict[str, float]] = {}
    for cls_name in classes:
        p_sub = {k: [p for p in v if str(p["label"]).lower() == cls_name] for k, v in predictions_by_img.items()}
        g_sub = {k: [g for g in v if str(g["label"]).lower() == cls_name] for k, v in ground_truth_by_img.items()}
        by_class[cls_name] = evaluate_detections(p_sub, g_sub, iou_threshold=iou_threshold, conf_threshold=conf_threshold)

    # 3. GT recall by depth bucket
    bucket_gt_counts: Dict[str, int] = defaultdict(int)
    bucket_tp_counts: Dict[str, int] = defaultdict(int)
    from .consensus import box_iou

    for key, gt_list in ground_truth_by_img.items():
        preds = [p for p in predictions_by_img.get(key, []) if float(p.get("conf", 1.0)) >= conf_threshold]
        for g in gt_list:
            bkt = _depth_bucket(g.get("center_3d"))
            bucket_gt_counts[bkt] += 1
            gbox = (float(g["x1"]), float(g["y1"]), float(g["x2"]), float(g["y2"]))
            hit = any(
                str(p["label"]).lower() == str(g["label"]).lower()
                and box_iou((float(p["x1"]), float(p["y1"]), float(p["x2"]), float(p["y2"])), gbox) >= iou_threshold
                for p in preds
            )
            if hit:
                bucket_tp_counts[bkt] += 1

    by_depth = {
        bkt: {
            "gt_count": int(cnt),
            "matched_tp": int(bucket_tp_counts[bkt]),
            "recall": round(bucket_tp_counts[bkt] / max(1, cnt), 4),
        }
        for bkt, cnt in sorted(bucket_gt_counts.items())
    }

    return {"by_view": by_view, "by_class": by_class, "by_depth_bucket": by_depth}
