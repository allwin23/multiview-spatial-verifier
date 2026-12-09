"""Weighted Boxes Fusion (WBF) for ensembling multiple 2D detectors."""

from __future__ import annotations

from typing import Dict, List, Sequence

from .consensus import box_iou, canonicalize_label
from .schemas import Detection2D, SceneFrame


def wbf_fuse_detections(
    detections_per_model: Sequence[List[Detection2D]],
    weights: Sequence[float] | None = None,
    iou_thresh: float = 0.55,
    skip_box_thresh: float = 0.20,
) -> List[Detection2D]:
    """Fuse predictions from multiple detectors via Weighted Boxes Fusion."""
    n_models = len(detections_per_model)
    if n_models == 0:
        return []
    w_list = list(weights) if weights is not None else [1.0] * n_models
    w_sum = max(1e-9, sum(w_list))

    flat: List[tuple[float, Detection2D]] = []
    for m_idx, dets in enumerate(detections_per_model):
        for d in dets:
            if d.conf >= skip_box_thresh:
                flat.append((w_list[m_idx], d))

    flat.sort(key=lambda item: item[1].conf * item[0], reverse=True)
    clusters: List[List[tuple[float, Detection2D]]] = []

    for w_val, det in flat:
        lbl = canonicalize_label(det.label)
        best_c = -1
        best_iou = 0.0
        for idx, cl in enumerate(clusters):
            anchor = cl[0][1]
            if canonicalize_label(anchor.label) != lbl:
                continue
            iou = box_iou(det.box, anchor.box)
            if iou >= iou_thresh and iou > best_iou:
                best_iou = iou
                best_c = idx
        if best_c >= 0:
            clusters[best_c].append((w_val, det))
        else:
            clusters.append([(w_val, det)])

    fused: List[Detection2D] = []
    for cl in clusters:
        c_weights = [w * d.conf for w, d in cl]
        cw_sum = max(1e-9, sum(c_weights))
        x1 = sum(d.x1 * cw for (_, d), cw in zip(cl, c_weights)) / cw_sum
        y1 = sum(d.y1 * cw for (_, d), cw in zip(cl, c_weights)) / cw_sum
        x2 = sum(d.x2 * cw for (_, d), cw in zip(cl, c_weights)) / cw_sum
        y2 = sum(d.y2 * cw for (_, d), cw in zip(cl, c_weights)) / cw_sum
        # Standard WBF confidence scaling across total model weights
        conf = min(1.0, sum(w * d.conf for w, d in cl) / w_sum)
        ref = cl[0][1]
        fused.append(
            Detection2D(
                scene_id=ref.scene_id,
                view_id=ref.view_id,
                label=canonicalize_label(ref.label),
                x1=round(x1, 2),
                y1=round(y1, 2),
                x2=round(x2, 2),
                y2=round(y2, 2),
                conf=round(conf, 4),
                source="wbf_ensemble",
            )
        )
    return fused


class EnsembleDetector:
    """Runs multiple `BaseDetector` backends and fuses their outputs via WBF."""

    def __init__(self, detectors: Sequence, weights: Sequence[float] | None = None, iou_thresh: float = 0.55) -> None:
        self.detectors = list(detectors)
        self.weights = weights
        self.iou_thresh = iou_thresh

    def predict(self, frame: SceneFrame) -> List[Detection2D]:
        per_model = [det.predict(frame) for det in self.detectors]
        return wbf_fuse_detections(per_model, weights=self.weights, iou_thresh=self.iou_thresh)
