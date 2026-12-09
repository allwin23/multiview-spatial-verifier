"""Geometric ground-plane depth scale estimation replacing hardcoded dataset scale factors."""

from __future__ import annotations

from typing import Tuple

import numpy as np

from .schemas import CameraCalibration


def estimate_ground_plane_depth_scale(
    depth_map: np.ndarray,
    calib: CameraCalibration,
    expected_cam_height_m: float = 1.35,
    lower_fraction: float = 0.68,
) -> Tuple[float, int]:
    """Estimate multiplicative metric depth scale factor using road-plane height prior.

    Instead of relying on static per-dataset multipliers (e.g., 0.86 / 0.80 / 0.64 in
    Ego3D-Bench), samples valid lower-image pixels below the horizon, lifts their
    camera-frame Y coordinates, and computes the median scale ratio.

    Returns:
        `(scale_factor, num_samples_used)` clamped safely to `[0.4, 2.5]`.
    """
    h, w = depth_map.shape[:2]
    y_start = max(0, min(h - 1, int(round(h * lower_fraction))))
    roi_depth = depth_map[y_start:h, :]

    cy = calib.intrinsic[1][2]
    fy = calib.intrinsic[1][1]
    ys = np.arange(y_start, h, dtype=np.float64)[:, None]

    # In pinhole camera coordinates (y down), ground plane lies at y_cam = +expected_cam_height_m
    y_cam = ((ys - cy) * roi_depth.astype(np.float64)) / max(1e-6, fy)
    valid_mask = np.isfinite(roi_depth) & (roi_depth > 1.5) & (roi_depth < 40.0) & (y_cam > 0.25)
    valid_y = y_cam[valid_mask]
    if valid_y.size < 25:
        return 1.0, int(valid_y.size)

    median_y = float(np.median(valid_y))
    raw_scale = expected_cam_height_m / max(1e-3, median_y)
    clamped = float(np.clip(raw_scale, 0.4, 2.5))
    return round(clamped, 4), int(valid_y.size)
