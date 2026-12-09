"""Confidence calibration (Expected Calibration Error) and validation threshold tuning."""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import numpy as np

from .consensus import box_iou
from .metrics import evaluate_detections


def compute_ece(
    predictions_by_img: Dict[Tuple[str, str], List[Dict]],
    ground_truth_by_img: Dict[Tuple[str, str], List[Dict]],
    iou_threshold: float = 0.50,
    num_bins: int = 10,
) -> Dict[str, object]:
    """Compute Expected Calibration Error (ECE) over predicted box confidences."""
    confs: List[float] = []
    correctness: List[float] = []

    for key, preds in predictions_by_img.items():
        gt_list = ground_truth_by_img.get(key, [])
        used = [False] * len(gt_list)
        ordered = sorted(preds, key=lambda p: float(p.get("conf", 0.0)), reverse=True)
        for p in ordered:
            pbox = (float(p["x1"]), float(p["y1"]), float(p["x2"]), float(p["y2"]))
            plbl = str(p["label"]).lower()
            best_iou = 0.0
            best_idx = -1
            for j, g in enumerate(gt_list):
                if used[j] or str(g["label"]).lower() != plbl:
                    continue
                iou = box_iou(pbox, (float(g["x1"]), float(g["y1"]), float(g["x2"]), float(g["y2"])))
                if iou > best_iou:
                    best_iou = iou
                    best_idx = j
            is_tp = 1.0 if (best_idx >= 0 and best_iou >= iou_threshold) else 0.0
            if is_tp == 1.0:
                used[best_idx] = True
            confs.append(float(p.get("conf", 0.0)))
            correctness.append(is_tp)

    if not confs:
        return {"ece": 0.0, "num_predictions": 0, "bins": []}

    conf_arr = np.asarray(confs, dtype=np.float64)
    corr_arr = np.asarray(correctness, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    bins_info: List[Dict] = []

    for i in range(num_bins):
        lo, hi = edges[i], edges[i + 1]
        if i == num_bins - 1:
            mask = (conf_arr >= lo) & (conf_arr <= hi)
        else:
            mask = (conf_arr >= lo) & (conf_arr < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        avg_conf = float(np.mean(conf_arr[mask]))
        avg_acc = float(np.mean(corr_arr[mask]))
        ece += (cnt / float(len(confs))) * abs(avg_acc - avg_conf)
        bins_info.append(
            {
                "range": [round(float(lo), 2), round(float(hi), 2)],
                "count": cnt,
                "avg_conf": round(avg_conf, 4),
                "accuracy": round(avg_acc, 4),
            }
        )

    return {"ece": round(float(ece), 4), "num_predictions": len(confs), "bins": bins_info}


def find_optimal_conf_threshold(
    predictions_by_img: Dict[Tuple[str, str], List[Dict]],
    ground_truth_by_img: Dict[Tuple[str, str], List[Dict]],
    candidates: Sequence[float] = (0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.70),
    iou_threshold: float = 0.50,
) -> Dict[str, float]:
    """Sweep confidence thresholds on a validation split to maximize F1."""
    best_thresh = float(candidates[0])
    best_f1 = -1.0
    best_metrics: Dict[str, float] = {}

    for th in candidates:
        m = evaluate_detections(
            predictions_by_img,
            ground_truth_by_img,
            iou_threshold=iou_threshold,
            conf_threshold=float(th),
        )
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_thresh = float(th)
            best_metrics = m

    return {"optimal_conf_threshold": best_thresh, **best_metrics}
