"""Evaluation metrics: Precision, Recall, F1, mAP@0.5 (11-pt/all-pt VOC AP), and p50/p95 latencies."""

from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .consensus import box_iou


def _compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """Compute exact area under the precision-recall envelope (VOC 2010+ all-point interpolation)."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_detections(
    predictions_by_image: Dict[Tuple[str, str], List[Dict]],
    ground_truth_by_image: Dict[Tuple[str, str], List[Dict]],
    iou_threshold: float = 0.50,
    conf_threshold: float = 0.25,
) -> Dict[str, float]:
    """Compute class-agnostic-summed micro Precision/Recall/F1 and macro mAP@0.5 across classes."""
    all_classes = set()
    for gt_list in ground_truth_by_image.values():
        for g in gt_list:
            all_classes.add(str(g["label"]).lower())
    for pred_list in predictions_by_image.values():
        for p in pred_list:
            if float(p.get("conf", 1.0)) >= conf_threshold:
                all_classes.add(str(p["label"]).lower())

    tp_total = 0
    fp_total = 0
    fn_total = 0
    ap_per_class: List[float] = []

    for cls_name in sorted(all_classes):
        cls_preds: List[Tuple[Tuple[str, str], float, Tuple[float, float, float, float]]] = []
        cls_gts: Dict[Tuple[str, str], List[Tuple[float, float, float, float]]] = {}
        matched_gts: Dict[Tuple[str, str], List[bool]] = {}
        n_gt_cls = 0

        for key, gt_list in ground_truth_by_image.items():
            boxes = [
                (float(g["x1"]), float(g["y1"]), float(g["x2"]), float(g["y2"]))
                for g in gt_list
                if str(g["label"]).lower() == cls_name
            ]
            cls_gts[key] = boxes
            matched_gts[key] = [False] * len(boxes)
            n_gt_cls += len(boxes)

        for key, pred_list in predictions_by_image.items():
            for p in pred_list:
                if str(p["label"]).lower() == cls_name:
                    cls_preds.append(
                        (
                            key,
                            float(p.get("conf", 1.0)),
                            (float(p["x1"]), float(p["y1"]), float(p["x2"]), float(p["y2"])),
                        )
                    )

        # Sort predictions descending by confidence with deterministic tie-breaking
        cls_preds.sort(key=lambda item: (item[1], item[0], item[2]), reverse=True)
        tp_curve = np.zeros(len(cls_preds), dtype=np.float64)
        fp_curve = np.zeros(len(cls_preds), dtype=np.float64)

        for i, (key, conf, pbox) in enumerate(cls_preds):
            gt_boxes = cls_gts.get(key, [])
            flags = matched_gts.get(key, [])
            best_iou = 0.0
            best_idx = -1
            for j, gbox in enumerate(gt_boxes):
                if flags[j]:
                    continue
                iou = box_iou(pbox, gbox)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = j
            if best_iou >= iou_threshold and best_idx >= 0:
                flags[best_idx] = True
                tp_curve[i] = 1.0
                if conf >= conf_threshold:
                    tp_total += 1
            else:
                fp_curve[i] = 1.0
                if conf >= conf_threshold:
                    fp_total += 1

        if n_gt_cls > 0:
            tp_above = sum(
                1
                for i, (_, conf, _) in enumerate(cls_preds)
                if conf >= conf_threshold and tp_curve[i] == 1.0
            )
            fn_total += max(0, n_gt_cls - tp_above)

            if len(cls_preds) > 0:
                cum_tp = np.cumsum(tp_curve)
                cum_fp = np.cumsum(fp_curve)
                recalls = cum_tp / float(n_gt_cls)
                precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
                ap_per_class.append(_compute_ap(recalls, precisions))
            else:
                ap_per_class.append(0.0)

    precision = tp_total / max(1, tp_total + fp_total) if (tp_total + fp_total) > 0 else 0.0
    recall = tp_total / max(1, tp_total + fn_total) if (tp_total + fn_total) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    map_50 = float(np.mean(ap_per_class)) if ap_per_class else 0.0

    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "mAP_50": round(map_50, 4),
        "tp": int(tp_total),
        "fp": int(fp_total),
        "fn": int(fn_total),
    }


def compute_latency_percentiles(latencies_ms: Sequence[float]) -> Dict[str, float]:
    """Return p50 and p95 latencies in milliseconds."""
    if not latencies_ms:
        return {"p50_ms": 0.0, "p95_ms": 0.0, "mean_ms": 0.0}
    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
    }
