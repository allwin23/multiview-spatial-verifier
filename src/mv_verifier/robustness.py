"""Robustness benchmark under Ego3D-Bench corruptions (motion blur & random occlusion)."""

from __future__ import annotations

import random
from typing import Dict, List, Sequence, Tuple

import torch

from .augmentations import apply_motion_blur_tensor, apply_occlusion_tensor
from .dataset import MultiViewDetectionDataset
from .metrics import evaluate_detections


@torch.inference_mode()
def evaluate_robustness(
    model: torch.nn.Module,
    dataset: MultiViewDetectionDataset,
    classes: Sequence[str],
    device: torch.device,
    conf_threshold: float = 0.35,
    iou_threshold: float = 0.50,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Compare clean vs. motion-blurred vs. occluded test performance."""
    random.seed(seed)
    model.eval()
    modes = ("clean", "motion_blur", "occlusion_15pct")
    results: Dict[str, Dict[str, float]] = {}

    for mode in modes:
        preds_by_key: Dict[Tuple[str, str], List[Dict]] = {}
        gt_by_key: Dict[Tuple[str, str], List[Dict]] = {}
        for idx in range(len(dataset)):
            sid, vid, _, raw_gt = dataset.samples[idx]
            key = (sid, vid)
            gt_by_key[key] = raw_gt
            img_tensor, _ = dataset[idx]
            if mode == "motion_blur":
                img_tensor = apply_motion_blur_tensor(img_tensor, degree=7, angle=15.0)
            elif mode == "occlusion_15pct":
                img_tensor = apply_occlusion_tensor(img_tensor, occlusion_percent=15.0)

            out = model([img_tensor.to(device)])[0]
            preds_by_key[key] = [
                {
                    "label": classes[c],
                    "x1": float(b[0]),
                    "y1": float(b[1]),
                    "x2": float(b[2]),
                    "y2": float(b[3]),
                    "conf": float(s),
                }
                for b, s, c in zip(
                    out["boxes"].detach().cpu().tolist(),
                    out["scores"].detach().cpu().tolist(),
                    out["labels"].detach().cpu().tolist(),
                )
                if 0 < c < len(classes) and s >= 0.05
            ]

        results[mode] = evaluate_detections(
            preds_by_key, gt_by_key, iou_threshold=iou_threshold, conf_threshold=conf_threshold
        )

    clean_map = results["clean"]["mAP_50"]
    results["retention"] = {
        "blur_map_retention": round(results["motion_blur"]["mAP_50"] / max(1e-6, clean_map), 4)
        if clean_map > 0
        else 0.0,
        "occlusion_map_retention": round(results["occlusion_15pct"]["mAP_50"] / max(1e-6, clean_map), 4)
        if clean_map > 0
        else 0.0,
    }
    return results
